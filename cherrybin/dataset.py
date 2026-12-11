"""Read samples straight out of a cherrybin archive, without a checkout.

A cherrybin archive keeps every payload in one append-only ``<db>.blobs``
file and records each file's ``(offset, size)`` in the sqlite ledger. That
is exactly what a dataset needs: load the index once, then serve each
sample with a single positional read (``os.pread``) from the blob file.
No files are materialized on disk and no per-sample ``open()`` hits the
shared filesystem.

Two flavours are provided:

``CherrybinDataset``
    Map-style (``__len__`` / ``__getitem__``), for random access and
    shuffling with a ``torch.utils.data.DataLoader`` sampler.

``CherrybinIterableDataset``
    Streams samples in blob-file order and coalesces neighbouring files
    into one large read, which is what a network filesystem is good at.
    Shards across DataLoader workers and distributed ranks, with optional
    block shuffling.

Both take ``memory=`` to choose how payload bytes are fetched:

``None`` (default)
    one ``os.pread`` per sample (or per coalesced span) from the blob file.
``"mmap"``
    map the blob file read-only; reads are page-cache slices. With
    ``populate=True`` the selected ranges are prefetched (``MADV_WILLNEED``).
``"ram"``
    copy the byte ranges the dataset selects into process memory up front
    (neighbouring ranges closer than ``max_gap`` are merged into one
    segment), so every later read is a memory slice. Load happens in the
    process that builds the dataset: with ``fork``-ed DataLoader workers
    (Linux default) the buffer is shared copy-on-write; with ``spawn``
    each worker reloads its own copy.

Torch is optional: when it is installed both classes subclass the
matching ``torch.utils.data`` base so ``DataLoader`` recognizes them;
otherwise they are plain Python iterables.

Example::

    from torch.utils.data import DataLoader
    from cherrybin.dataset import CherrybinDataset

    def decode(sample):
        image = PIL.Image.open(io.BytesIO(sample.data)).convert("RGB")
        label = sample.relpath.split("/")[-2]
        return to_tensor(image), classes[label]

    ds = CherrybinDataset("/mnt/shared/archives", "imagenet",
                          prefix="train/", transform=decode)
    loader = DataLoader(ds, batch_size=256, shuffle=True, num_workers=8)
"""

from __future__ import annotations

import bisect
import mmap
import os
import random
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, NamedTuple

from .core import DEFAULT_IO_CHUNK, open_readonly, resolve_blob_file, resolve_current

try:  # torch is optional
    from torch.utils.data import Dataset as _MapBase
    from torch.utils.data import IterableDataset as _IterBase
    from torch.utils.data import get_worker_info as _get_worker_info
except ImportError:  # pragma: no cover - exercised only without torch
    _MapBase = object
    _IterBase = object

    def _get_worker_info():
        return None


__all__ = [
    "BlobEntry",
    "Sample",
    "CherrybinReader",
    "CherrybinDataset",
    "CherrybinIterableDataset",
]


class BlobEntry(NamedTuple):
    """Where one benchmark file lives inside the blob file."""

    benchmark: str
    relpath: str
    hash: str
    offset: int
    size: int


class Sample(NamedTuple):
    """What a dataset yields when no ``transform`` is given."""

    benchmark: str
    relpath: str
    data: bytes


Transform = Callable[[Sample], Any]
EntryFilter = Callable[[BlobEntry], bool]


def resolve_archive(path: str) -> str:
    """Accept an archive ``.db`` or a published directory with ``current.txt``."""
    if os.path.isdir(path):
        return resolve_current(path)
    return path


# ---------------------------------------------------------------------------
# Low-level reader
# ---------------------------------------------------------------------------


class CherrybinReader:
    """Read-only, fork- and pickle-safe access to an archive's payloads.

    The sqlite ledger is only touched by :meth:`entries`; payload reads use
    ``os.pread`` on the blob file, which needs no seek state, so one reader
    can be shared by threads. The file descriptor is dropped on pickling
    and reopened per process, so the reader survives being sent to
    ``spawn``-ed DataLoader workers.
    """

    def __init__(self, archive: str):
        self.db_path = os.path.abspath(resolve_archive(archive))
        self.blob_path = resolve_blob_file(self.db_path)
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(self.db_path)
        if not os.path.exists(self.blob_path):
            raise FileNotFoundError(self.blob_path)
        self._fd: int | None = None
        self._pid: int | None = None
        # memory="mmap"
        self._mm: mmap.mmap | None = None
        self._mm_pid: int | None = None
        self._mm_advise: list[tuple[int, int]] = []
        self.mmapped = False
        # memory="ram": sorted, non-overlapping (start, bytes) segments
        self._seg_starts: list[int] = []
        self._segments: list[tuple[int, bytes]] = []
        self._ram_ranges: list[tuple[int, int]] = []

    # -- memory modes ----------------------------------------------------------

    def enable_mmap(self, populate: Iterable[tuple[int, int]] | None = None) -> None:
        """Serve reads from a read-only mmap of the blob file.

        ``populate`` is an iterable of ``(offset, size)`` ranges to prefetch
        into the page cache (``MADV_WILLNEED``) every time a process maps it.
        """
        self.mmapped = True
        self._mm_advise = _merge_spans(_spans(populate or []), max_gap=0)
        self._mmap()

    def _mmap(self) -> mmap.mmap | None:
        pid = os.getpid()
        if self._mm is None or self._mm_pid != pid:
            if os.path.getsize(self.blob_path) == 0:
                return None
            with open(self.blob_path, "rb") as f:
                self._mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            self._mm_pid = pid
            if hasattr(self._mm, "madvise") and hasattr(mmap, "MADV_WILLNEED"):
                page = mmap.PAGESIZE
                for start, end in self._mm_advise:
                    aligned = start - start % page
                    try:
                        self._mm.madvise(mmap.MADV_WILLNEED, aligned, end - aligned)
                    except (OSError, ValueError):
                        pass
        return self._mm

    def cache_ranges(self, ranges: Iterable[tuple[int, int]], *, max_gap: int = 1 << 20) -> int:
        """Copy ``(offset, size)`` ranges of the blob file into RAM.

        Ranges closer than ``max_gap`` bytes are merged into one segment
        (one big read beats many small ones; the gap bytes are kept too).
        Reads fully inside a segment are then served from memory, anything
        else falls back to disk. Returns the bytes held in RAM.
        """
        new = _merge_spans(_spans(ranges), max_gap=max_gap)
        self._ram_ranges = _merge_spans(new + self._ram_ranges, max_gap=0)
        self._load_segments()
        return self.cached_bytes

    def cache_entries(self, entries: Iterable[BlobEntry], *, max_gap: int = 1 << 20) -> int:
        """``cache_ranges`` over the byte ranges of ``entries``."""
        return self.cache_ranges(((e.offset, e.size) for e in entries), max_gap=max_gap)

    @property
    def cached_bytes(self) -> int:
        return sum(len(buf) for _, buf in self._segments)

    def _load_segments(self) -> None:
        have = dict(self._segments)
        segments = []
        for start, end in self._ram_ranges:
            buf = have.get(start)
            if buf is None or len(buf) != end - start:
                buf = self._pread(start, end - start)
            segments.append((start, buf))
        self._segments = segments
        self._seg_starts = [start for start, _ in segments]

    def _from_ram(self, offset: int, size: int, *, view: bool = False) -> bytes | memoryview | None:
        i = bisect.bisect_right(self._seg_starts, offset) - 1
        if i < 0:
            return None
        start, buf = self._segments[i]
        lo = offset - start
        if lo + size > len(buf):
            return None
        if view:
            return memoryview(buf)[lo : lo + size]
        return buf[lo : lo + size]

    # -- index ---------------------------------------------------------------

    def benchmarks(self) -> list[str]:
        con = open_readonly(self.db_path)
        try:
            return [
                row[0]
                for row in con.execute(
                    "SELECT DISTINCT benchmark FROM benchmark_files ORDER BY benchmark"
                )
            ]
        finally:
            con.close()

    def entries(
        self,
        benchmarks: str | Sequence[str] | None = None,
        *,
        prefix: str | None = None,
        suffix: str | tuple[str, ...] | None = None,
        filter: EntryFilter | None = None,
        order: str = "offset",
    ) -> list[BlobEntry]:
        """List the files to serve.

        ``benchmarks`` limits to one or more benchmark names (all if None).
        ``prefix`` / ``suffix`` match against ``relpath``; ``filter`` is an
        arbitrary predicate. ``order`` is ``"offset"`` (blob-file order,
        best for sequential reads) or ``"relpath"`` (deterministic by name).
        """
        if order not in ("offset", "relpath"):
            raise ValueError(f"order must be 'offset' or 'relpath', got {order!r}")

        sql = (
            "SELECT bf.benchmark, bf.relpath, b.hash, b.offset, b.size "
            "FROM benchmark_files bf JOIN blobs b ON b.hash = bf.hash"
        )
        where: list[str] = []
        params: list[Any] = []
        if benchmarks is not None:
            if isinstance(benchmarks, str):
                benchmarks = [benchmarks]
            benchmarks = list(benchmarks)
            where.append(f"bf.benchmark IN ({','.join('?' * len(benchmarks))})")
            params.extend(benchmarks)
        if prefix:
            # substr() rather than LIKE: relpaths may contain % or _.
            where.append("substr(bf.relpath, 1, ?) = ?")
            params.extend([len(prefix), prefix])
        if where:
            sql += " WHERE " + " AND ".join(where)
        if order == "offset":
            sql += " ORDER BY b.offset, bf.benchmark, bf.relpath"
        else:
            sql += " ORDER BY bf.benchmark, bf.relpath"

        con = open_readonly(self.db_path)
        try:
            rows = con.execute(sql, params).fetchall()
        finally:
            con.close()

        out: list[BlobEntry] = []
        for bench, relpath, digest, offset, size in rows:
            if offset is None:
                raise KeyError(f"blob {digest} ({bench}/{relpath}) has no offset")
            entry = BlobEntry(bench, relpath, digest, offset, size)
            if suffix is not None and not relpath.endswith(suffix):
                continue
            if filter is not None and not filter(entry):
                continue
            out.append(entry)
        return out

    # -- payload -------------------------------------------------------------

    def _fileno(self) -> int:
        pid = os.getpid()
        if self._fd is None or self._pid != pid:
            self._fd = os.open(self.blob_path, os.O_RDONLY)
            self._pid = pid
        return self._fd

    def read_range(self, offset: int, size: int) -> bytes:
        """Return ``size`` bytes at ``offset`` of the blob file (a copy)."""
        return self._get(offset, size, view=False)

    def view_range(self, offset: int, size: int) -> bytes | memoryview:
        """Like :meth:`read_range` but zero-copy when the bytes are in memory.

        With ``memory="mmap"`` or ``"ram"`` this returns a ``memoryview``
        into the mapping / RAM segment (no copy, pages fault in lazily for
        mmap); otherwise it falls back to a ``pread`` copy. Used to build
        Arrow tables that sit directly on the archive.
        """
        return self._get(offset, size, view=True)

    def view(self, entry: BlobEntry) -> bytes | memoryview:
        return self.view_range(entry.offset, entry.size)

    def _get(self, offset: int, size: int, *, view: bool) -> bytes | memoryview:
        if size == 0:
            return b""
        if self._ram_ranges:
            if not self._segments:  # unpickled in a new process: reload
                self._load_segments()
            data = self._from_ram(offset, size, view=view)
            if data is not None:
                return data
        if self.mmapped:
            mm = self._mmap()
            if mm is not None and offset + size <= len(mm):
                if view:
                    return memoryview(mm)[offset : offset + size]
                return mm[offset : offset + size]
        return self._pread(offset, size)

    def _pread(self, offset: int, size: int) -> bytes:
        fd = self._fileno()
        data = os.pread(fd, size, offset)
        if len(data) == size:
            return data
        # Short reads are legal (large sizes, network FS): keep going.
        parts = [data]
        got = len(data)
        while got < size:
            chunk = os.pread(fd, size - got, offset + got)
            if not chunk:
                raise OSError(
                    f"unexpected EOF in {self.blob_path} at offset {offset + got} "
                    f"(wanted {size} bytes from {offset})"
                )
            parts.append(chunk)
            got += len(chunk)
        return b"".join(parts)

    def read(self, entry: BlobEntry) -> bytes:
        return self.read_range(entry.offset, entry.size)

    def close(self) -> None:
        """Release the fd, the mmap and any RAM segments."""
        if self._fd is not None and self._pid == os.getpid():
            os.close(self._fd)
        self._fd = None
        self._pid = None
        if self._mm is not None and self._mm_pid == os.getpid():
            try:
                self._mm.close()
            except BufferError:  # a memoryview (e.g. an Arrow table) still uses it
                pass
        self._mm = None
        self._mm_pid = None
        self._segments = []
        self._seg_starts = []

    def __enter__(self) -> CherrybinReader:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            if self._fd is not None and self._pid == os.getpid():
                os.close(self._fd)
        except Exception:
            pass

    def __getstate__(self):
        state = self.__dict__.copy()
        # Process-local handles and the RAM copy are not sent to spawned
        # workers; each reopens / reloads lazily on its first read.
        state["_fd"] = None
        state["_pid"] = None
        state["_mm"] = None
        state["_mm_pid"] = None
        state["_segments"] = []
        state["_seg_starts"] = []
        return state


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


def _make_sample(entry: BlobEntry, data: bytes) -> Sample:
    return Sample(entry.benchmark, entry.relpath, data)


class _Base:
    def _init_base(
        self,
        archive: str,
        benchmarks: str | Sequence[str] | None,
        *,
        prefix: str | None,
        suffix: str | tuple[str, ...] | None,
        filter: EntryFilter | None,
        transform: Transform | None,
        order: str,
        memory: str | None,
        populate: bool,
        max_gap: int,
    ) -> None:
        if memory not in (None, "mmap", "ram"):
            raise ValueError(f"memory must be None, 'mmap' or 'ram', got {memory!r}")
        self.reader = CherrybinReader(archive)
        self.entries: list[BlobEntry] = self.reader.entries(
            benchmarks, prefix=prefix, suffix=suffix, filter=filter, order=order
        )
        self.transform = transform
        self.memory = memory
        ranges = [(e.offset, e.size) for e in self.entries]
        if memory == "mmap":
            self.reader.enable_mmap(populate=ranges if populate else None)
        elif memory == "ram":
            self.reader.cache_ranges(ranges, max_gap=max_gap)

    def _apply(self, entry: BlobEntry, data: bytes) -> Any:
        sample = _make_sample(entry, data)
        return self.transform(sample) if self.transform is not None else sample

    @property
    def total_bytes(self) -> int:
        return sum(e.size for e in self.entries)


class CherrybinDataset(_Base, _MapBase):
    """Map-style dataset: ``ds[i]`` reads the i-th file from the blob file.

    ``archive`` is an archive ``.db`` path or a published directory holding
    ``current.txt``. ``memory`` / ``populate`` / ``max_gap``: see the
    module docstring. Each item is ``transform(Sample(benchmark, relpath,
    data))``, or the raw :class:`Sample` when ``transform`` is None.
    Entries default to blob-file order so a sequential sampler reads the
    blob file front to back.
    """

    def __init__(
        self,
        archive: str,
        benchmarks: str | Sequence[str] | None = None,
        *,
        prefix: str | None = None,
        suffix: str | tuple[str, ...] | None = None,
        filter: EntryFilter | None = None,
        transform: Transform | None = None,
        order: str = "offset",
        memory: str | None = None,
        populate: bool = False,
        max_gap: int = 1 << 20,
    ):
        self._init_base(
            archive,
            benchmarks,
            prefix=prefix,
            suffix=suffix,
            filter=filter,
            transform=transform,
            order=order,
            memory=memory,
            populate=populate,
            max_gap=max_gap,
        )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> Any:
        entry = self.entries[index]
        return self._apply(entry, self.reader.read(entry))

    def __iter__(self) -> Iterator[Any]:
        for i in range(len(self)):
            yield self[i]


def _merge_spans(spans: Iterable[tuple[int, int]], *, max_gap: int) -> list[tuple[int, int]]:
    """Sort half-open ``(start, end)`` spans and join those at most ``max_gap`` apart."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(sp for sp in spans if sp[1] > sp[0]):
        if merged and start <= merged[-1][1] + max_gap:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _spans(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """``(offset, size)`` -> ``(start, end)``."""
    return [(o, o + n) for o, n in ranges]


def _group_contiguous(entries: Sequence[BlobEntry], max_bytes: int) -> list[list[BlobEntry]]:
    """Group offset-ordered entries into runs readable with one ``pread``.

    A run grows while each entry starts where the previous one ended (or
    re-reads the same blob, for a file shared by two benchmarks) and the
    run stays under ``max_bytes``. A single file bigger than ``max_bytes``
    gets a run of its own.
    """
    groups: list[list[BlobEntry]] = []
    current: list[BlobEntry] = []
    start = end = 0
    for entry in entries:
        e_end = entry.offset + entry.size
        if current and start <= entry.offset <= end and max(end, e_end) - start <= max_bytes:
            current.append(entry)
            end = max(end, e_end)
            continue
        if current:
            groups.append(current)
        current = [entry]
        start, end = entry.offset, e_end
    if current:
        groups.append(current)
    return groups


class CherrybinIterableDataset(_Base, _IterBase):
    """Streaming dataset: coalesced sequential reads from the blob file.

    Neighbouring files are read together in spans of up to ``io_chunk``
    bytes, then sliced into samples. Work is split by span across
    distributed ranks (``rank`` / ``world_size``) and DataLoader workers,
    so every sample is produced exactly once per epoch.

    ``shuffle=True`` shuffles the span order and the samples inside each
    span (a block shuffle: reads stay large and sequential). Call
    :meth:`set_epoch` each epoch to get a new order; all ranks must use
    the same ``seed``.
    """

    def __init__(
        self,
        archive: str,
        benchmarks: str | Sequence[str] | None = None,
        *,
        prefix: str | None = None,
        suffix: str | tuple[str, ...] | None = None,
        filter: EntryFilter | None = None,
        transform: Transform | None = None,
        io_chunk: int = DEFAULT_IO_CHUNK,
        shuffle: bool = False,
        seed: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        memory: str | None = None,
        populate: bool = False,
        max_gap: int = 1 << 20,
    ):
        if io_chunk < 1:
            raise ValueError(f"io_chunk must be >= 1, got {io_chunk}")
        self._init_base(
            archive,
            benchmarks,
            prefix=prefix,
            suffix=suffix,
            filter=filter,
            transform=transform,
            order="offset",
            memory=memory,
            populate=populate,
            max_gap=max_gap,
        )
        self.io_chunk = io_chunk
        self.groups = _group_contiguous(self.entries, io_chunk)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.rank, self.world_size = _dist_info(rank, world_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        """Samples this rank yields per epoch (summed over its workers)."""
        return sum(len(g) for g in self._rank_groups())

    def _ordered_groups(self) -> list[list[BlobEntry]]:
        if not self.shuffle:
            return self.groups
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.groups)))
        rng.shuffle(order)
        return [self.groups[i] for i in order]

    def _rank_groups(self) -> list[list[BlobEntry]]:
        return self._ordered_groups()[self.rank :: self.world_size]

    def __iter__(self) -> Iterator[Any]:
        groups = self._rank_groups()
        info = _get_worker_info()
        if info is not None:
            groups = groups[info.id :: info.num_workers]

        rng = random.Random(f"{self.seed}:{self.epoch}:{self.rank}") if self.shuffle else None
        for group in groups:
            yield from self._read_group(group, rng)

    def _read_group(self, group: list[BlobEntry], rng: random.Random | None) -> Iterable[Any]:
        start = group[0].offset
        end = max(e.offset + e.size for e in group)
        buf = memoryview(self.reader.read_range(start, end - start))
        items = list(group)
        if rng is not None:
            rng.shuffle(items)
        for entry in items:
            lo = entry.offset - start
            yield self._apply(entry, bytes(buf[lo : lo + entry.size]))


def _dist_info(rank: int | None, world_size: int | None) -> tuple[int, int]:
    if rank is not None and world_size is not None:
        if not 0 <= rank < world_size:
            raise ValueError(f"rank {rank} out of range for world_size {world_size}")
        return rank, world_size
    if rank is not None or world_size is not None:
        raise ValueError("pass both rank and world_size, or neither")
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except ImportError:
        pass
    return 0, 1
