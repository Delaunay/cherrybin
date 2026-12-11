"""Load the datasets bundled in a cherrybin archive as their usual Python types.

A milabench archive stores each benchmark's prepared tree (``data/...``,
``cache/...``). The loaders below read those files straight out of the blob
file and hand back objects that behave like the ones the benchmark would
get from disk:

==================  ==============================================  ==========================
on-disk format      loader                                          behaves like
==================  ==============================================  ==========================
HF ``.arrow``       :func:`load_hf` (``load_from_disk`` dirs and    ``datasets.Dataset`` /
                    the ``load_dataset`` cache)                     ``datasets.DatasetDict``
``.parquet``        :func:`load_parquet`                            ``datasets.Dataset`` /
                                                                    ``datasets.DatasetDict``
class sub-folders   :class:`ImageFolder`                            ``torchvision.datasets.ImageFolder``
``.tar`` shards     :class:`WebDataset`                             ``webdataset.WebDataset``
anything else       :class:`ArchiveFS` (``open`` / ``listdir``)     files on disk
==================  ==============================================  ==========================

:func:`load` picks the loader from the files under ``root``::

    from cherrybin.loaders import load

    train = load(archive, "timm", "data/imagenet/train", transform=tf)   # ImageFolder
    wiki = load(archive, "llama", "cache/huggingface/datasets/wikitext", split="train")

``archive`` is an archive ``.db`` or a published directory with
``current.txt``. Every loader takes ``memory=None | "mmap" | "ram"`` (see
:mod:`cherrybin.dataset`); Arrow / Parquet loaders default to ``"mmap"`` so
tables are zero-copy views of the blob file, like ``load_from_disk``.

Optional dependencies are imported lazily: ``datasets`` + ``pyarrow`` for
Arrow / Parquet, ``Pillow`` for the default image loader, ``torch`` for the
DataLoader base classes.
"""

from __future__ import annotations

import io
import json
import posixpath
import random
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from .dataset import (
    BlobEntry,
    CherrybinReader,
    _dist_info,
    _get_worker_info,
    _IterBase,
    _MapBase,
)

__all__ = [
    "ArchiveFS",
    "ImageFolder",
    "WebDataset",
    "load",
    "load_hf",
    "load_parquet",
    "IMG_EXTENSIONS",
]

# Same list as torchvision.datasets.folder.IMG_EXTENSIONS
IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def _norm(root: str) -> str:
    root = root.strip("/")
    return root + "/" if root else ""


# ---------------------------------------------------------------------------
# Virtual filesystem over one benchmark
# ---------------------------------------------------------------------------


class _MemoryFile(io.RawIOBase):
    """Seekable read-only file over a bytes / memoryview, without copying it."""

    def __init__(self, buf):
        self._buf = memoryview(buf).cast("B")
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        n = min(len(b), len(self._buf) - self._pos)
        if n <= 0:
            return 0
        b[:n] = self._buf[self._pos : self._pos + n]
        self._pos += n
        return n

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self._pos + offset
        elif whence == io.SEEK_END:
            pos = len(self._buf) + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        if pos < 0:
            raise ValueError("negative seek position")
        self._pos = pos
        return pos

    def tell(self) -> int:
        return self._pos

    def close(self) -> None:
        self._buf = memoryview(b"")
        super().close()


class ArchiveFS:
    """Read-only, path-based view of one benchmark (or a sub-tree of it).

    Paths are the archive relpaths (``data/...``, ``cache/...``), relative
    to ``root`` when one is given. Use it for formats without a dedicated
    loader: ``torch.load(fs.open("data/weights.pt"))``.
    """

    def __init__(
        self,
        archive: str,
        benchmark: str,
        root: str = "",
        *,
        memory: str | None = None,
        populate: bool = False,
        max_gap: int = 1 << 20,
        reader: CherrybinReader | None = None,
    ):
        if memory not in (None, "mmap", "ram"):
            raise ValueError(f"memory must be None, 'mmap' or 'ram', got {memory!r}")
        self.benchmark = benchmark
        self.root = _norm(root)
        self.reader = reader or CherrybinReader(archive)
        entries = self.reader.entries(benchmark, prefix=self.root or None)
        n = len(self.root)
        self._files: dict[str, BlobEntry] = {e.relpath[n:]: e for e in entries}
        if not self._files:
            known = self.reader.benchmarks()
            if benchmark not in known:
                raise KeyError(f"benchmark {benchmark!r} not in archive (has: {known})")
            raise FileNotFoundError(f"no files under {benchmark}:{self.root or '/'}")
        self._dirs: set[str] = {""}
        for path in self._files:
            parent = posixpath.dirname(path)
            while parent not in self._dirs:
                self._dirs.add(parent)
                parent = posixpath.dirname(parent)
        ranges = [(e.offset, e.size) for e in entries]
        if memory == "mmap":
            self.reader.enable_mmap(populate=ranges if populate else None)
        elif memory == "ram":
            self.reader.cache_ranges(ranges, max_gap=max_gap)

    # -- queries ---------------------------------------------------------------

    def files(self, prefix: str = "") -> list[str]:
        prefix = _norm(prefix)
        return sorted(p for p in self._files if p.startswith(prefix))

    def entry(self, path: str) -> BlobEntry:
        try:
            return self._files[path.strip("/")]
        except KeyError:
            raise FileNotFoundError(f"{self.benchmark}:{self.root}{path}") from None

    def exists(self, path: str) -> bool:
        path = path.strip("/")
        return path in self._files or path in self._dirs

    def isdir(self, path: str) -> bool:
        return path.strip("/") in self._dirs

    def isfile(self, path: str) -> bool:
        return path.strip("/") in self._files

    def listdir(self, path: str = "") -> list[str]:
        path = path.strip("/")
        if path not in self._dirs:
            raise FileNotFoundError(f"{self.benchmark}:{self.root}{path}")
        children = {
            p[len(path) + 1 :].split("/", 1)[0] if path else p.split("/", 1)[0]
            for p in list(self._files) + list(self._dirs)
            if p and (not path or p.startswith(path + "/"))
        }
        return sorted(children)

    def getsize(self, path: str) -> int:
        return self.entry(path).size

    # -- reads -----------------------------------------------------------------

    def read(self, path: str) -> bytes:
        return self.reader.read(self.entry(path))

    def view(self, path: str) -> bytes | memoryview:
        return self.reader.view(self.entry(path))

    def open(self, path: str, mode: str = "rb"):
        """File object for ``path``: binary (``"rb"``) or text (``"r"``)."""
        if mode not in ("rb", "r"):
            raise ValueError("archive is read-only: mode must be 'rb' or 'r'")
        f = io.BufferedReader(_MemoryFile(self.view(path)))
        return f if mode == "rb" else io.TextIOWrapper(f, encoding="utf-8")


# ---------------------------------------------------------------------------
# Image folders (torchvision.datasets.ImageFolder)
# ---------------------------------------------------------------------------


def pil_loader(data: bytes):
    """Default image decoder, same as torchvision's ``pil_loader``."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        return img.convert("RGB")


class ImageFolder(_MapBase):
    """Drop-in for ``torchvision.datasets.ImageFolder`` reading from an archive.

    Expects ``root/<class>/**/<file>``. ``classes``, ``class_to_idx``,
    ``samples``, ``imgs`` and ``targets`` match torchvision's, including the
    sample order, so indices line up with an on-disk ImageFolder. Sample
    paths are archive relpaths. ``loader`` takes the file's **bytes**
    (torchvision's takes a path); the default decodes with PIL to RGB.
    """

    def __init__(
        self,
        archive: str,
        benchmark: str,
        root: str,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
        loader: Callable[[bytes], Any] = pil_loader,
        is_valid_file: Callable[[str], bool] | None = None,
        allow_empty: bool = False,
        *,
        extensions: tuple[str, ...] | None = IMG_EXTENSIONS,
        memory: str | None = None,
        populate: bool = False,
        max_gap: int = 1 << 20,
    ):
        if extensions is not None and is_valid_file is not None:
            raise ValueError("pass either extensions or is_valid_file, not both")
        self.fs = ArchiveFS(
            archive, benchmark, root, memory=memory, populate=populate, max_gap=max_gap
        )
        self.root = self.fs.root
        self.transform = transform
        self.target_transform = target_transform
        self.loader = loader
        self.extensions = extensions

        if is_valid_file is None:
            exts = tuple(e.lower() for e in extensions or ())

            def is_valid_file(path: str) -> bool:
                return path.lower().endswith(exts)

        self.classes = sorted(d for d in self.fs.listdir("") if self.fs.isdir(d))
        if not self.classes:
            raise FileNotFoundError(f"no class folders under {benchmark}:{self.root}")
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        by_class: dict[str, list[str]] = {c: [] for c in self.classes}
        for path in self.fs.files():
            cls = path.split("/", 1)[0]
            if cls in by_class and "/" in path and is_valid_file(path):
                by_class[cls].append(path)

        samples: list[tuple[str, int]] = []
        empty = []
        for cls in self.classes:
            paths = by_class[cls]
            if not paths:
                empty.append(cls)
            # torchvision: sorted(os.walk(class_dir)) then sorted(fnames)
            paths.sort(key=lambda p: (posixpath.dirname(p), posixpath.basename(p)))
            samples.extend((self.root + p, self.class_to_idx[cls]) for p in paths)
        if empty and not allow_empty:
            raise FileNotFoundError(f"found no valid file for classes {', '.join(empty)}")

        self.samples = samples
        self.imgs = samples
        self.targets = [t for _, t in samples]
        n = len(self.root)
        self._entries = [self.fs.entry(p[n:]) for p, _ in samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        target = self.samples[index][1]
        sample = self.loader(self.fs.reader.read(self._entries[index]))
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return sample, target

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({self.fs.benchmark}:{self.root}, "
            f"{len(self)} samples, {len(self.classes)} classes)"
        )


# ---------------------------------------------------------------------------
# Hugging Face datasets (.arrow / .parquet)
# ---------------------------------------------------------------------------

# <name>-<split>.arrow, <name>-<split>-00000-of-00004.arrow (load_dataset cache)
_HF_CACHE_SPLIT = re.compile(r"-(?P<split>[A-Za-z0-9_.]+?)(?:-\d{5}-of-\d{5})?\.arrow$")
# train-00000-of-00002.parquet, train.parquet, test-0000.parquet (hub layout)
_PARQUET_SPLIT = re.compile(r"^(?P<split>[A-Za-z0-9_.]+?)(?:[-_]\d+(?:-of-\d+)?)?(?:-[0-9a-f]{8,})?\.parquet$")


def _require_hf():
    try:
        import datasets
        import pyarrow as pa
    except ImportError as exc:  # pragma: no cover
        raise ImportError("loading HF datasets needs `pip install datasets pyarrow`") from exc
    return datasets, pa


def _arrow_table(pa, buf):
    source = pa.py_buffer(buf)
    try:
        return pa.ipc.open_stream(source).read_all()
    except pa.ArrowInvalid:
        return pa.ipc.open_file(source).read_all()


def _read_json(fs: ArchiveFS, path: str) -> dict | None:
    return json.loads(fs.read(path)) if fs.isfile(path) else None


def _hf_dataset(fs: ArchiveFS, files: list[str], split: str | None, table_fn):
    datasets, pa = _require_hf()
    from datasets.table import InMemoryTable

    tables = [table_fn(pa, fs.view(p)) for p in files]
    table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]

    info = None
    raw = _read_json(fs, posixpath.join(posixpath.dirname(files[0]), "dataset_info.json"))
    if raw is not None:
        try:
            info = datasets.DatasetInfo.from_dict(raw)
        except Exception:
            info = None
    return datasets.Dataset(
        InMemoryTable(table), info=info, split=datasets.Split(split) if split else None
    )


def _from_disk_dir(fs: ArchiveFS, d: str, split: str | None):
    """One ``Dataset.save_to_disk`` directory (``state.json`` + arrow shards)."""
    state = _read_json(fs, posixpath.join(d, "state.json")) or {}
    names = [f["filename"] for f in state.get("_data_files", [])]
    files = [posixpath.join(d, n) for n in names] or [
        p for p in fs.files(d) if posixpath.dirname(p) == d and p.endswith(".arrow")
    ]
    return _hf_dataset(fs, files, split or state.get("_split"), _arrow_table)


def _select_split(groups: dict, split: str | None, what: str) -> dict:
    if split is not None:
        if split not in groups:
            raise KeyError(f"split {split!r} not found in {what} (has: {sorted(groups)})")
        return {split: groups[split]}
    return groups


def load_hf(
    archive: str,
    benchmark: str,
    root: str = "",
    *,
    split: str | None = None,
    memory: str | None = "mmap",
    populate: bool = False,
    max_gap: int = 1 << 20,
):
    """Load HF Arrow data under ``root`` as ``Dataset`` / ``DatasetDict``.

    Handles both layouts milabench archives hold:

    * ``save_to_disk`` output (``state.json`` / ``dataset_dict.json``), as
      ``datasets.load_from_disk`` would;
    * the ``load_dataset`` cache (``.../<config>/<version>/<hash>/<name>-<split>*.arrow``):
      point ``root`` at the dataset's cache folder, or anything above it
      that holds a single build of it.

    Returns a ``Dataset`` when ``split`` is given or there is one split,
    a ``DatasetDict`` otherwise.
    """
    datasets, _ = _require_hf()
    fs = ArchiveFS(archive, benchmark, root, memory=memory, populate=populate, max_gap=max_gap)

    # save_to_disk: DatasetDict
    dd = _read_json(fs, "dataset_dict.json")
    if dd is not None:
        groups = {s: s for s in dd.get("splits", [])}
        groups = _select_split(groups, split, f"{benchmark}:{fs.root}")
        out = {s: _from_disk_dir(fs, d, s) for s, d in groups.items()}
        return out[split] if split else datasets.DatasetDict(out)
    # save_to_disk: Dataset
    if fs.isfile("state.json"):
        return _from_disk_dir(fs, "", split)

    # load_dataset cache: group arrow files by (directory, split)
    arrows = [p for p in fs.files() if p.endswith(".arrow")]
    if not arrows:
        raise FileNotFoundError(f"no .arrow files under {benchmark}:{fs.root or '/'}")
    by_dir: dict[str, dict[str, list[str]]] = {}
    for p in arrows:
        m = _HF_CACHE_SPLIT.search(posixpath.basename(p))
        s = m.group("split") if m else "train"
        by_dir.setdefault(posixpath.dirname(p), {}).setdefault(s, []).append(p)
    if len(by_dir) > 1:
        raise ValueError(
            f"several dataset builds under {benchmark}:{fs.root or '/'}: "
            f"{sorted(by_dir)}; pass one of them as root"
        )
    groups = _select_split(next(iter(by_dir.values())), split, f"{benchmark}:{fs.root}")
    out = {s: _hf_dataset(fs, sorted(files), s, _arrow_table) for s, files in groups.items()}
    if len(out) == 1:
        return next(iter(out.values()))
    return datasets.DatasetDict(out)


def _parquet_table(pa, buf):
    import pyarrow.parquet as pq

    return pq.read_table(pa.BufferReader(pa.py_buffer(buf)))


def load_parquet(
    archive: str,
    benchmark: str,
    root: str = "",
    *,
    split: str | None = None,
    memory: str | None = "mmap",
    populate: bool = False,
    max_gap: int = 1 << 20,
):
    """Load ``.parquet`` files under ``root`` as ``Dataset`` / ``DatasetDict``.

    The split comes from a ``<split>/`` folder or a ``<split>-NNNNN-of-NNNNN``
    file name (hub layout); files matching neither are ``train``, like
    ``load_dataset("parquet", data_files=...)``.
    """
    datasets, _ = _require_hf()
    fs = ArchiveFS(archive, benchmark, root, memory=memory, populate=populate, max_gap=max_gap)
    files = [p for p in fs.files() if p.endswith(".parquet")]
    if not files:
        raise FileNotFoundError(f"no .parquet files under {benchmark}:{fs.root or '/'}")

    known = {"train", "test", "validation", "valid", "val", "dev"}
    groups: dict[str, list[str]] = {}
    for p in files:
        parts = p.split("/")
        s = next((d for d in reversed(parts[:-1]) if d in known), None)
        if s is None:
            m = _PARQUET_SPLIT.match(parts[-1])
            s = m.group("split") if m and m.group("split") in known else "train"
        groups.setdefault(s, []).append(p)
    groups = _select_split(groups, split, f"{benchmark}:{fs.root}")
    out = {s: _hf_dataset(fs, sorted(f), s, _parquet_table) for s, f in groups.items()}
    if len(out) == 1:
        return next(iter(out.values()))
    return datasets.DatasetDict(out)


# ---------------------------------------------------------------------------
# WebDataset tar shards
# ---------------------------------------------------------------------------


def _tar_samples(buf, url: str) -> Iterator[dict]:
    """Group a tar shard's members into webdataset samples.

    Same grouping as ``webdataset``: key = member path up to the first dot
    of its basename, field = the rest (lower-cased); a sample ends when the
    key changes.
    """
    import tarfile

    current: dict | None = None
    with tarfile.open(fileobj=io.BufferedReader(_MemoryFile(buf)), mode="r|") as tar:
        for member in tar:
            if not member.isfile():
                continue
            dirname, base = posixpath.split(member.name)
            if base.startswith(".") or "." not in base:
                continue
            stem, ext = base.split(".", 1)
            key = posixpath.join(dirname, stem)
            if current is None or current["__key__"] != key:
                if current is not None:
                    yield current
                current = {"__key__": key, "__url__": url}
            current[ext.lower()] = tar.extractfile(member).read()
    if current is not None:
        yield current


class WebDataset(_IterBase):
    """Iterate webdataset ``.tar`` shards stored in an archive.

    Yields the same dicts as ``webdataset.WebDataset(urls)`` before any
    ``.decode()``: ``{"__key__", "__url__", "<ext>": bytes, ...}``, passed
    through ``transform`` when given. Shards are split across distributed
    ranks then DataLoader workers; ``shuffle`` shuffles shard order (with
    ``seed`` + :meth:`set_epoch`) and samples within a ``shuffle_buffer``.
    ``shards`` picks shard files under ``root`` by suffix / glob (default:
    every ``.tar``).
    """

    def __init__(
        self,
        archive: str,
        benchmark: str,
        root: str = "",
        *,
        shards: str | Sequence[str] | None = None,
        transform: Callable[[dict], Any] | None = None,
        shuffle: bool = False,
        shuffle_buffer: int = 1000,
        seed: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        memory: str | None = None,
        populate: bool = False,
        max_gap: int = 1 << 20,
    ):
        import fnmatch

        self.fs = ArchiveFS(
            archive, benchmark, root, memory=memory, populate=populate, max_gap=max_gap
        )
        tars = [p for p in self.fs.files() if p.endswith(".tar")]
        if shards is not None:
            patterns = [shards] if isinstance(shards, str) else list(shards)
            tars = [p for p in tars if any(fnmatch.fnmatch(p, pat) for pat in patterns)]
        if not tars:
            raise FileNotFoundError(f"no .tar shards under {benchmark}:{self.fs.root or '/'}")
        self.shards = tars
        self.transform = transform
        self.shuffle = shuffle
        self.shuffle_buffer = max(1, shuffle_buffer)
        self.seed = seed
        self.epoch = 0
        self.rank, self.world_size = _dist_info(rank, world_size)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _my_shards(self) -> list[str]:
        shards = list(self.shards)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(shards)
        shards = shards[self.rank :: self.world_size]
        info = _get_worker_info()
        if info is not None:
            shards = shards[info.id :: info.num_workers]
        return shards

    def _raw(self) -> Iterator[dict]:
        for shard in self._my_shards():
            url = f"cherrybin://{self.fs.benchmark}/{self.fs.root}{shard}"
            yield from _tar_samples(self.fs.view(shard), url)

    def __iter__(self) -> Iterator[Any]:
        samples = self._raw()
        if self.shuffle:
            info = _get_worker_info()
            wid = info.id if info is not None else 0
            samples = _buffer_shuffle(
                samples, self.shuffle_buffer, random.Random(f"{self.seed}:{self.epoch}:{self.rank}:{wid}")
            )
        for sample in samples:
            yield self.transform(sample) if self.transform is not None else sample


def _buffer_shuffle(it: Iterator, size: int, rng: random.Random) -> Iterator:
    buf: list = []
    for item in it:
        if len(buf) < size:
            buf.append(item)
            continue
        i = rng.randrange(size)
        buf[i], item = item, buf[i]
        yield item
    rng.shuffle(buf)
    yield from buf


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_KINDS = ("hf", "parquet", "imagefolder", "webdataset", "fs")


def detect(archive: str, benchmark: str, root: str = "") -> str:
    """Guess which loader fits the files under ``root``."""
    fs = ArchiveFS(archive, benchmark, root)
    files = fs.files()
    if fs.isfile("dataset_dict.json") or fs.isfile("state.json"):
        return "hf"
    if any(p.endswith(".arrow") for p in files):
        return "hf"
    if any(p.endswith(".parquet") for p in files):
        return "parquet"
    if any(p.endswith(".tar") for p in files):
        return "webdataset"
    images = [p for p in files if "/" in p and p.lower().endswith(IMG_EXTENSIONS)]
    if images and len(images) >= len(files) // 2:
        return "imagefolder"
    return "fs"


def load(archive: str, benchmark: str, root: str = "", *, kind: str = "auto", **kwargs):
    """Open the dataset under ``benchmark:root`` with the matching loader.

    ``kind`` is ``"auto"`` (see :func:`detect`) or one of ``hf``,
    ``parquet``, ``imagefolder``, ``webdataset``, ``fs``. Extra keyword
    arguments go to the loader (``split=``, ``transform=``, ``memory=`` ...).
    """
    if kind == "auto":
        kind = detect(archive, benchmark, root)
    if kind == "hf":
        return load_hf(archive, benchmark, root, **kwargs)
    if kind == "parquet":
        return load_parquet(archive, benchmark, root, **kwargs)
    if kind == "imagefolder":
        return ImageFolder(archive, benchmark, root, **kwargs)
    if kind == "webdataset":
        return WebDataset(archive, benchmark, root, **kwargs)
    if kind == "fs":
        return ArchiveFS(archive, benchmark, root, **kwargs)
    raise ValueError(f"kind must be 'auto' or one of {_KINDS}, got {kind!r}")
