"""cherrybin.loaders must behave like the on-disk dataset they replace.

Each test builds a real dataset on disk with its usual library, stores the
tree in an archive, then compares the cherrybin loader with the library
reading the same tree from disk.
"""

import io
import os
import tarfile

import pytest

from cherrybin.core import update_files
from cherrybin.loaders import ArchiveFS, ImageFolder, WebDataset, detect, load

MODES = [None, "mmap", "ram"]


def _archive(tmp_path, src, bench="bench"):
    db = str(tmp_path / "archive.db")
    update_files(db, [(bench, [(str(src), "")])])
    return db


# ---------------------------------------------------------------------------
# ArchiveFS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("memory", MODES)
def test_archive_fs(tmp_path, memory):
    src = tmp_path / "src"
    (src / "data" / "sub").mkdir(parents=True)
    (src / "data" / "a.txt").write_text("hello\nworld\n")
    (src / "data" / "sub" / "b.bin").write_bytes(os.urandom(4096))
    db = _archive(tmp_path, src)

    fs = ArchiveFS(db, "bench", memory=memory)
    assert fs.listdir() == ["data"]
    assert fs.listdir("data") == ["a.txt", "sub"]
    assert fs.isdir("data/sub") and fs.isfile("data/a.txt") and not fs.exists("nope")
    assert fs.read("data/sub/b.bin") == (src / "data" / "sub" / "b.bin").read_bytes()
    with fs.open("data/a.txt", "r") as f:
        assert f.readlines() == ["hello\n", "world\n"]
    with fs.open("data/sub/b.bin") as f:
        f.seek(100)
        assert f.read(10) == (src / "data" / "sub" / "b.bin").read_bytes()[100:110]

    sub = ArchiveFS(db, "bench", "data/sub")
    assert sub.files() == ["b.bin"]
    with pytest.raises(FileNotFoundError):
        ArchiveFS(db, "bench", "missing")
    with pytest.raises(KeyError):
        ArchiveFS(db, "other")


def test_archive_fs_torch_load(tmp_path):
    torch = pytest.importorskip("torch")
    src = tmp_path / "src"
    (src / "data").mkdir(parents=True)
    t = torch.arange(10.0)
    torch.save({"w": t}, src / "data" / "w.pt")
    fs = load(_archive(tmp_path, src), "bench", kind="fs", memory="mmap")
    assert torch.equal(torch.load(fs.open("data/w.pt"))["w"], t)


# ---------------------------------------------------------------------------
# ImageFolder
# ---------------------------------------------------------------------------


@pytest.fixture
def image_tree(tmp_path):
    PIL = pytest.importorskip("PIL.Image")
    root = tmp_path / "src" / "data" / "imagenet" / "train"
    layout = {
        "n01": ["b.JPEG", "a.png", "x/c.jpg", "x.y/d.jpg"],
        "n02": ["z.jpg", "readme.txt"],
        "a_cls": ["0.webp"],
    }
    for i, (cls, names) in enumerate(layout.items()):
        for j, name in enumerate(names):
            path = root / cls / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith(".txt"):
                path.write_text("not an image")
                continue
            fmt = {"png": "PNG", "webp": "WEBP"}.get(name.rsplit(".", 1)[1].lower(), "JPEG")
            PIL.new("RGB", (8 + j, 6 + i), (i * 40, j * 30, 99)).save(path, format=fmt)
    return tmp_path / "src", root


@pytest.mark.parametrize("memory", MODES)
def test_imagefolder_matches_torchvision(tmp_path, image_tree, memory):
    tv = pytest.importorskip("torchvision.datasets")
    import numpy as np

    src, root = image_tree
    db = _archive(tmp_path, src, "timm")
    ours = ImageFolder(db, "timm", "data/imagenet/train", memory=memory)
    ref = tv.ImageFolder(str(root))

    assert ours.classes == ref.classes
    assert ours.class_to_idx == ref.class_to_idx
    assert ours.targets == ref.targets
    assert [os.path.relpath(p, root) for p, _ in ref.samples] == [
        p.removeprefix("data/imagenet/train/") for p, _ in ours.samples
    ]
    assert len(ours) == len(ref)
    for i in range(len(ref)):
        (a, ta), (b, tb) = ours[i], ref[i]
        assert ta == tb
        assert np.array_equal(np.asarray(a), np.asarray(b))

    assert detect(db, "timm", "data/imagenet/train") == "imagefolder"
    assert isinstance(load(db, "timm", "data/imagenet/train"), ImageFolder)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_imagefolder_dataloader(tmp_path, image_tree, num_workers):
    pytest.importorskip("torchvision")
    from torch.utils.data import DataLoader
    from torchvision import transforms

    src, _ = image_tree
    db = _archive(tmp_path, src, "timm")
    tf = transforms.Compose([transforms.Resize((4, 4)), transforms.ToTensor()])
    ds = ImageFolder(db, "timm", "data/imagenet/train", transform=tf, memory="ram")
    targets = []
    for x, y in DataLoader(ds, batch_size=2, num_workers=num_workers):
        assert x.shape[1:] == (3, 4, 4)
        targets.extend(y.tolist())
    assert sorted(targets) == sorted(ds.targets)


# ---------------------------------------------------------------------------
# Hugging Face datasets
# ---------------------------------------------------------------------------


def _rows(n, off=0):
    return {"id": list(range(off, off + n)), "text": [f"row {i}" for i in range(off, off + n)]}


@pytest.mark.parametrize("memory", MODES)
def test_hf_load_from_disk_dict(tmp_path, memory):
    datasets = pytest.importorskip("datasets")
    out = tmp_path / "src" / "data" / "ds"
    dd = datasets.DatasetDict(
        {
            "train": datasets.Dataset.from_dict(_rows(50)),
            "test": datasets.Dataset.from_dict(_rows(7, 1000)),
        }
    )
    dd.save_to_disk(str(out), num_shards={"train": 3, "test": 1})
    db = _archive(tmp_path, tmp_path / "src")

    ref = datasets.load_from_disk(str(out))
    ours = load(db, "bench", "data/ds", memory=memory)
    assert isinstance(ours, datasets.DatasetDict)
    assert set(ours) == set(ref)
    for split in ref:
        assert ours[split].to_dict() == ref[split].to_dict()
        assert ours[split].features == ref[split].features
        assert str(ours[split].split) == split

    test = load(db, "bench", "data/ds", split="test", memory=memory)
    assert test.to_dict() == ref["test"].to_dict()
    with pytest.raises(KeyError):
        load(db, "bench", "data/ds", split="nope")


def test_hf_load_from_disk_single(tmp_path):
    datasets = pytest.importorskip("datasets")
    out = tmp_path / "src" / "data" / "one"
    ref = datasets.Dataset.from_dict(_rows(20)).map(lambda r: {"n": len(r["text"])})
    ref.save_to_disk(str(out))
    db = _archive(tmp_path, tmp_path / "src")
    ours = load(db, "bench", "data/one")
    assert isinstance(ours, datasets.Dataset)
    assert ours.to_dict() == datasets.load_from_disk(str(out)).to_dict()


@pytest.mark.parametrize("memory", MODES)
def test_hf_load_dataset_cache(tmp_path, memory):
    datasets = pytest.importorskip("datasets")
    import json

    raw = tmp_path / "raw"
    raw.mkdir()
    for split, n in (("train", 40), ("validation", 5)):
        with open(raw / f"{split}.jsonl", "w") as f:
            for r in range(n):
                f.write(json.dumps({"id": r, "text": f"{split} {r}"}) + "\n")
    cache = tmp_path / "src" / "cache" / "huggingface" / "datasets"
    ref = datasets.load_dataset(
        "json",
        data_files={s: str(raw / f"{s}.jsonl") for s in ("train", "validation")},
        cache_dir=str(cache),
    )
    db = _archive(tmp_path, tmp_path / "src")

    ours = load(db, "bench", "cache/huggingface/datasets", memory=memory)
    assert isinstance(ours, datasets.DatasetDict)
    for split in ref:
        assert ours[split].to_dict() == ref[split].to_dict()
        assert ours[split].features == ref[split].features
    val = load(db, "bench", "cache/huggingface/datasets", split="validation")
    assert len(val) == 5


def test_hf_mmap_is_zero_copy(tmp_path):
    datasets = pytest.importorskip("datasets")
    import pyarrow as pa

    out = tmp_path / "src" / "data" / "big"
    datasets.Dataset.from_dict({"x": list(range(500_000))}).save_to_disk(str(out))
    db = _archive(tmp_path, tmp_path / "src")
    before = pa.total_allocated_bytes()
    ds = load(db, "bench", "data/big", memory="mmap")
    assert len(ds) == 500_000 and ds[123_456]["x"] == 123_456
    assert pa.total_allocated_bytes() - before < 100_000  # 4 MB column not copied


def test_hf_dataset_in_dataloader(tmp_path):
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    out = tmp_path / "src" / "data" / "ds"
    datasets.Dataset.from_dict(_rows(30)).save_to_disk(str(out))
    ds = load(_archive(tmp_path, tmp_path / "src"), "bench", "data/ds").with_format("torch")
    ids = []
    for batch in DataLoader(ds, batch_size=4, num_workers=2):
        ids.extend(batch["id"].tolist())
    assert sorted(ids) == list(range(30))


def test_parquet(tmp_path):
    datasets = pytest.importorskip("datasets")
    base = tmp_path / "src" / "cache" / "hub" / "data"
    base.mkdir(parents=True)
    datasets.Dataset.from_dict(_rows(10)).to_parquet(str(base / "train-00000-of-00002.parquet"))
    datasets.Dataset.from_dict(_rows(10, 10)).to_parquet(str(base / "train-00001-of-00002.parquet"))
    datasets.Dataset.from_dict(_rows(3, 100)).to_parquet(str(base / "test-00000-of-00001.parquet"))
    db = _archive(tmp_path, tmp_path / "src")

    ref = datasets.load_dataset(
        "parquet",
        data_files={
            "train": [str(base / f"train-0000{i}-of-00002.parquet") for i in range(2)],
            "test": str(base / "test-00000-of-00001.parquet"),
        },
        cache_dir=str(tmp_path / "hfcache"),
    )
    assert detect(db, "bench", "cache/hub") == "parquet"
    ours = load(db, "bench", "cache/hub")
    for split in ref:
        assert ours[split].to_dict() == ref[split].to_dict()
    assert load(db, "bench", "cache/hub", split="test").to_dict() == ref["test"].to_dict()


# ---------------------------------------------------------------------------
# WebDataset
# ---------------------------------------------------------------------------


def _write_shard(path, start, n):
    with tarfile.open(path, "w") as tar:
        for i in range(start, start + n):
            for ext, data in (("cls", str(i % 3).encode()), ("txt", f"sample {i}".encode())):
                info = tarfile.TarInfo(f"s/{i:06d}.{ext}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


@pytest.fixture
def shards(tmp_path):
    d = tmp_path / "src" / "data" / "wds"
    d.mkdir(parents=True)
    for k in range(4):
        _write_shard(d / f"shard-{k:04d}.tar", k * 10, 10)
    return d


@pytest.mark.parametrize("memory", MODES)
def test_webdataset_matches_library(tmp_path, shards, memory):
    wds = pytest.importorskip("webdataset")
    db = _archive(tmp_path, tmp_path / "src")
    urls = sorted(str(p) for p in shards.glob("*.tar"))
    ref = [
        {k: v for k, v in s.items() if k != "__url__"}
        for s in wds.WebDataset(urls, shardshuffle=False, empty_check=False)
    ]
    ds = load(db, "bench", "data/wds", memory=memory)
    assert isinstance(ds, WebDataset)
    ours = [{k: v for k, v in s.items() if k != "__url__"} for s in ds]
    assert [{k: v for k, v in s.items() if k != "__local_path__"} for s in ref] == ours


@pytest.mark.parametrize("num_workers", [0, 1, 3, 8])
def test_webdataset_dataloader_shards(tmp_path, shards, num_workers):
    pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    db = _archive(tmp_path, tmp_path / "src")
    ds = WebDataset(
        db, "bench", "data/wds", shuffle=True, shuffle_buffer=7, transform=lambda s: s["__key__"]
    )
    for epoch in range(2):
        ds.set_epoch(epoch)
        keys = [k for batch in DataLoader(ds, batch_size=4, num_workers=num_workers) for k in batch]
        assert sorted(keys) == [f"s/{i:06d}" for i in range(40)]

    parts = [
        [s["__key__"] for s in WebDataset(db, "bench", "data/wds", rank=r, world_size=2)]
        for r in range(2)
    ]
    assert sorted(parts[0] + parts[1]) == [f"s/{i:06d}" for i in range(40)]
    assert not set(parts[0]) & set(parts[1])
    picked = WebDataset(db, "bench", "data/wds", shards="shard-000[01].tar")
    assert len(list(picked)) == 20


def test_load_rejects_unknown_kind(tmp_path, shards):
    db = _archive(tmp_path, tmp_path / "src")
    with pytest.raises(ValueError):
        load(db, "bench", "data/wds", kind="zip")
