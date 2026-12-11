"""Tests for cherrybin.dataset: read samples straight from the blob file."""

import os
import pickle

import pytest

from cherrybin.core import publish, update_files
from cherrybin.dataset import (
    BlobEntry,
    CherrybinDataset,
    CherrybinIterableDataset,
    CherrybinReader,
    Sample,
    _group_contiguous,
    _merge_spans,
)

MODES = [None, "mmap", "ram"]


@pytest.fixture
def archive(tmp_path):
    """Two benchmarks; one file shared, several sizes, nested dirs."""
    src = tmp_path / "src"
    files = {
        "img": {
            "train/cat/0.bin": b"c" * 10,
            "train/cat/1.bin": os.urandom(5000),
            "train/dog/0.bin": os.urandom(70_000),
            "val/dog/0.bin": b"v" * 33,
            "shared.bin": b"shared data",
            "empty.bin": b"",
        },
        "txt": {
            "a.txt": b"hello",
            "shared.bin": b"shared data",
        },
    }
    for bench, tree in files.items():
        for rel, data in tree.items():
            path = src / bench / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    db = str(tmp_path / "local.db")
    update_files(db, [(b, [(str(src / b), "")]) for b in files])
    return db, files


def _expected(files, benchmarks=None, prefix=""):
    return {
        (b, r): d
        for b, tree in files.items()
        if benchmarks is None or b in benchmarks
        for r, d in tree.items()
        if r.startswith(prefix)
    }


@pytest.mark.parametrize("memory", MODES)
def test_map_dataset_reads_every_file(archive, memory):
    db, files = archive
    ds = CherrybinDataset(db, memory=memory)
    got = {(s.benchmark, s.relpath): s.data for s in ds}
    assert got == _expected(files)
    assert len(ds) == len(got)
    assert all(isinstance(s, Sample) for s in ds)


@pytest.mark.parametrize("memory", MODES)
def test_map_dataset_filters(archive, memory):
    db, files = archive
    ds = CherrybinDataset(db, "img", prefix="train/", memory=memory)
    assert {(s.benchmark, s.relpath): s.data for s in ds} == _expected(
        files, ["img"], "train/"
    )

    ds = CherrybinDataset(db, ["img", "txt"], suffix=".txt")
    assert [(s.benchmark, s.relpath) for s in ds] == [("txt", "a.txt")]

    ds = CherrybinDataset(db, filter=lambda e: e.size > 1000)
    assert sorted(s.relpath for s in ds) == ["train/cat/1.bin", "train/dog/0.bin"]


def test_prefix_is_not_a_like_pattern(archive):
    db, _ = archive
    assert len(CherrybinDataset(db, prefix="t_ain/")) == 0
    assert len(CherrybinDataset(db, prefix="%")) == 0


def test_transform_and_order(archive):
    db, files = archive
    ds = CherrybinDataset(
        db, "img", transform=lambda s: (s.relpath, len(s.data)), order="relpath"
    )
    assert [ds[i] for i in range(len(ds))] == sorted(
        (r, len(d)) for r, d in files["img"].items()
    )
    offsets = [e.offset for e in CherrybinDataset(db).entries]
    assert offsets == sorted(offsets)


def test_accepts_published_dir(archive, tmp_path):
    db, files = archive
    shared = str(tmp_path / "shared")
    publish(db, shared, "v1")
    ds = CherrybinDataset(shared, "txt")
    assert {s.relpath: s.data for s in ds} == files["txt"]


def test_reader_benchmarks_and_missing(archive, tmp_path):
    db, _ = archive
    assert CherrybinReader(db).benchmarks() == ["img", "txt"]
    with pytest.raises(FileNotFoundError):
        CherrybinReader(str(tmp_path / "nope.db"))
    with pytest.raises(ValueError):
        CherrybinDataset(db, memory="gpu")


@pytest.mark.parametrize("memory", MODES)
def test_pickle_roundtrip(archive, memory):
    db, files = archive
    ds = CherrybinDataset(db, memory=memory)
    _ = ds[0]  # open fd / mmap / segments before pickling
    clone = pickle.loads(pickle.dumps(ds))
    assert clone.reader._fd is None and clone.reader._mm is None
    assert clone.reader._segments == []
    assert {(s.benchmark, s.relpath): s.data for s in clone} == _expected(files)
    if memory == "ram":
        assert clone.reader.cached_bytes > 0  # reloaded lazily on first read


def test_ram_cache_merges_gaps_and_falls_back(archive):
    db, files = archive
    # Cache only the two cat files: they are adjacent so one segment.
    ds = CherrybinDataset(db, "img", prefix="train/cat/", memory="ram")
    r = ds.reader
    assert len(r._segments) == 1
    assert r.cached_bytes == 10 + 5000
    # A read outside the cached range still works (pread fallback).
    dog = CherrybinReader(db).entries("img", prefix="train/dog/")[0]
    assert r.read(dog) == files["img"]["train/dog/0.bin"]


def test_ram_cache_max_gap(archive):
    db, _ = archive
    entries = CherrybinReader(db).entries("img")[::2]  # every other file: real gaps
    spans = [(e.offset, e.offset + e.size) for e in entries]
    gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    assert max(gaps) > 0
    tight = CherrybinReader(db)
    tight.cache_entries(entries, max_gap=0)
    loose = CherrybinReader(db)
    loose.cache_entries(entries, max_gap=1 << 30)
    assert len(loose._segments) == 1
    assert len(tight._segments) > 1
    assert tight.cached_bytes == sum(e.size for e in entries)
    for e in entries:
        assert tight.read(e) == loose.read(e) == CherrybinReader(db).read(e)


def test_mmap_populate(archive):
    db, files = archive
    ds = CherrybinDataset(db, memory="mmap", populate=True)
    assert ds.reader._mm_advise
    assert {(s.benchmark, s.relpath): s.data for s in ds} == _expected(files)


def test_merge_spans_and_grouping():
    assert _merge_spans([(10, 20), (0, 5), (5, 8), (30, 40)], max_gap=0) == [
        (0, 8),
        (10, 20),
        (30, 40),
    ]
    assert _merge_spans([(0, 5), (8, 10)], max_gap=3) == [(0, 10)]
    assert _merge_spans([(0, 0)], max_gap=0) == []

    e = lambda o, n: BlobEntry("b", f"{o}", "h", o, n)  # noqa: E731
    # contiguous, shared (same offset twice), gap, oversize
    groups = _group_contiguous([e(0, 4), e(4, 4), e(4, 4), e(20, 4), e(24, 100)], 16)
    assert [[x.offset for x in g] for g in groups] == [[0, 4, 4], [20], [24]]


@pytest.mark.parametrize("memory", MODES)
@pytest.mark.parametrize("io_chunk", [1, 64, 1 << 20])
def test_iterable_dataset(archive, memory, io_chunk):
    db, files = archive
    ds = CherrybinIterableDataset(db, io_chunk=io_chunk, memory=memory)
    got = [(s.benchmark, s.relpath, s.data) for s in ds]
    assert len(got) == len(ds) == len(_expected(files))
    assert {(b, r): d for b, r, d in got} == _expected(files)


def test_iterable_shuffle_and_ranks(archive):
    db, files = archive
    expected = set(_expected(files))
    plain = [(s.benchmark, s.relpath) for s in CherrybinIterableDataset(db, io_chunk=1)]

    ds = CherrybinIterableDataset(db, io_chunk=1, shuffle=True, seed=3)
    e0 = [(s.benchmark, s.relpath) for s in ds]
    assert [(s.benchmark, s.relpath) for s in ds] == e0  # deterministic
    ds.set_epoch(1)
    e1 = [(s.benchmark, s.relpath) for s in ds]
    assert set(e0) == set(e1) == expected
    assert e0 != plain or e1 != plain

    shards = []
    for rank in range(3):
        rds = CherrybinIterableDataset(
            db, io_chunk=1, shuffle=True, seed=7, rank=rank, world_size=3
        )
        items = [(s.benchmark, s.relpath) for s in rds]
        assert len(items) == len(rds)
        shards.append(items)
    flat = [x for shard in shards for x in shard]
    assert len(flat) == len(set(flat)) == len(expected)

    with pytest.raises(ValueError):
        CherrybinIterableDataset(db, rank=0)
    with pytest.raises(ValueError):
        CherrybinIterableDataset(db, rank=3, world_size=3)


# ---------------------------------------------------------------------------
# torch DataLoader integration (skipped without torch)
# ---------------------------------------------------------------------------


def _key_len(sample):
    return f"{sample.benchmark}/{sample.relpath}", len(sample.data)


WORKERS = [0, 1, 2, 4, 8]  # 8 > number of samples/spans: some workers idle


def _all_keys(files):
    return sorted(f"{b}/{r}" for b, r in _expected(files))


@pytest.mark.parametrize("memory", MODES)
@pytest.mark.parametrize("num_workers", WORKERS)
def test_torch_dataloader_map(archive, memory, num_workers):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    db, files = archive
    ds = CherrybinDataset(db, transform=_key_len, memory=memory)
    assert isinstance(ds, torch.utils.data.Dataset)
    keys, sizes = [], {}
    for epoch in range(2):
        keys = []
        for k, n in DataLoader(ds, batch_size=3, shuffle=True, num_workers=num_workers):
            keys.extend(k)
            sizes.update(zip(k, n.tolist()))
        assert sorted(keys) == _all_keys(files), f"epoch {epoch}"
    assert sizes == {f"{b}/{r}": len(d) for (b, r), d in _expected(files).items()}


@pytest.mark.parametrize("memory", MODES)
@pytest.mark.parametrize("num_workers", WORKERS)
@pytest.mark.parametrize("io_chunk", [1, 1 << 20])
def test_torch_dataloader_iterable(archive, memory, num_workers, io_chunk):
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    db, files = archive
    ds = CherrybinIterableDataset(
        db, transform=_key_len, io_chunk=io_chunk, memory=memory, shuffle=True
    )
    assert isinstance(ds, torch.utils.data.IterableDataset)
    for epoch in range(2):
        ds.set_epoch(epoch)
        keys = []
        for k, _ in DataLoader(ds, batch_size=2, num_workers=num_workers):
            keys.extend(k)
        assert sorted(keys) == _all_keys(files), f"epoch {epoch}"


@pytest.mark.parametrize("memory", MODES)
@pytest.mark.parametrize("cls", [CherrybinDataset, CherrybinIterableDataset])
def test_torch_dataloader_spawn_persistent(archive, memory, cls):
    """spawn workers get a pickled dataset: fd/mmap/RAM rebuilt per worker."""
    pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    db, files = archive
    ds = cls(db, transform=_key_len, memory=memory)
    loader = DataLoader(
        ds,
        batch_size=2,
        num_workers=2,
        multiprocessing_context="spawn",
        persistent_workers=True,
    )
    for _ in range(2):
        keys = [k for batch, _ in loader for k in batch]
        assert sorted(keys) == _all_keys(files)
