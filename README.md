# cherrybin

[![Tests](https://github.com/Delaunay/cherrybin/actions/workflows/test.yml/badge.svg?branch=master)](https://github.com/Delaunay/cherrybin/actions/workflows/test.yml)

A SQLite-backed, content-addressed archive for benchmark datasets that:

- live on a shared network filesystem which handles one big file well
  but handles many small files poorly,
- are read far more often than they're written, with updates coming
  from a single writer at a time (never concurrent),
- are organized into named, overlapping "benchmarks" that often share
  files with each other, and
- evolve over time as the benchmark suite changes.

Instead of one giant `tar` you unpack in full every time, cherrybin
stores every file's content once (deduped by SHA-256 hash) in a single
`.db` file, and maps benchmark names to the files they need. You check
out only the benchmark(s) you're about to run, and shared files are
never duplicated on disk, in the archive, or over the network.

```bash
pip install -e .
```

## Concepts

- **Archive**: a single SQLite file (`blobs` table + `benchmark_files`
  table). Deliberately just one file, so copying/transferring it over
  a network filesystem is one big sequential operation instead of many
  small ones.
- **Build**: done locally, against a fast local disk with reliable
  file locking. Scans a source tree laid out as
  `<source>/<benchmark_name>/<relative/path>`, hashes each file, and
  only stores blobs that aren't already present.
- **Publish**: copies the finished local archive to the shared drive
  under a new versioned filename (`archive_v42.db`) and atomically
  flips a `current.txt` pointer. Readers only ever open a fully-written
  file — there's no window where a reader could see a half-written
  archive, so **no file lock is needed for reads**. An advisory lock
  (`.publish.lock`, using atomic `O_CREAT|O_EXCL` rather than
  `flock`/`fcntl`, since real file locks are unreliable over NFS/SMB)
  only guards against two people publishing at the same time.
- **Checkout**: opens the shared archive read-only/immutable and
  materializes one benchmark's files into a local directory. A local
  hash-keyed blob cache means files shared across benchmarks, or
  unchanged between runs, are hardlinked rather than re-read from the
  archive.

## Quick start

```bash
# Build a local archive from a source tree laid out as
# <source>/<benchmark_name>/<files...>
cherrybin build local.db /path/to/source_tree

# See what's in it
cherrybin list --db local.db

# Publish it to the shared drive
cherrybin publish local.db /mnt/shared/bench_archives --version v1

# Elsewhere (or later): check out just one benchmark
cherrybin checkout my_benchmark ./workdir/my_benchmark ./blob_cache \
    --shared_dir /mnt/shared/bench_archives

# Update one benchmark's files and republish
cherrybin build local.db /path/to/source_tree --benchmark my_benchmark
cherrybin publish local.db /mnt/shared/bench_archives --version v2

# Drop a retired benchmark and reclaim its now-unreferenced blobs
cherrybin remove local.db old_benchmark
cherrybin gc local.db
```

`cherrybin checkout` and `cherrybin list` both accept either `--db
<path>` (a direct path to an archive file) or `--shared_dir <dir>` (a
directory containing `current.txt`, always resolving to the latest
published version).

## Reading datasets straight from an archive

No checkout needed: `cherrybin.dataset` and `cherrybin.loaders` read
samples straight out of the `<db>.blobs` payload file with one positional
read each (the sqlite ledger gives every file's offset and size). They work
in a `torch.utils.data.DataLoader` with any `num_workers` (0..N, fork or
spawn), and with distributed ranks.

```python
from torch.utils.data import DataLoader
from cherrybin.dataset import CherrybinDataset, CherrybinIterableDataset

# Map-style: random access, works with shuffle=True / any sampler
ds = CherrybinDataset("/mnt/shared/bench_archives", "my_benchmark",
                      prefix="data/train/", transform=decode)  # decode(Sample) -> tensor
loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=8)

# Streaming: neighbouring files coalesced into large sequential reads,
# sharded across workers and ranks, optional block shuffle
ds = CherrybinIterableDataset(archive, "my_benchmark", shuffle=True, io_chunk=64 << 20)
```

Each item is `transform(Sample(benchmark, relpath, data))`, or the
`Sample` itself without a transform.

### Holding payloads in memory

Every dataset and loader takes `memory=`:

| `memory` | reads served from |
|---|---|
| `None` (default) | `os.pread` on the blob file |
| `"mmap"` | a read-only mmap of the blob file; `populate=True` prefetches the selected ranges (`MADV_WILLNEED`) |
| `"ram"` | the byte ranges the dataset selects, copied into RAM up front. Ranges closer than `max_gap` (default 1 MiB) are merged into one read |

With `"ram"`, fork-ed DataLoader workers (the Linux default) share the
parent's copy; spawn-ed workers each reload their own. The lower-level
`CherrybinReader` exposes `enable_mmap()`, `cache_ranges()` and
`cache_entries()` to cache any explicit range.

### Bundled datasets as their usual types

`cherrybin.loaders` returns objects that behave like the dataset read
from disk:

| files under `root` | loader | behaves like |
|---|---|---|
| `save_to_disk` dirs, `load_dataset` cache (`.arrow`) | `load_hf` | `datasets.Dataset` / `DatasetDict` |
| `.parquet` | `load_parquet` | `datasets.Dataset` / `DatasetDict` |
| `<class>/<image>` folders | `ImageFolder` | `torchvision.datasets.ImageFolder` (same classes, sample order, targets) |
| `.tar` shards | `WebDataset` | `webdataset.WebDataset` samples |
| anything else | `ArchiveFS` | `open()` / `listdir()` / `read()` over the tree |

`load()` picks the loader from the files it finds:

```python
from cherrybin.loaders import load

train = load(archive, "timm", "data/imagenet/train", transform=tf)          # ImageFolder
wiki  = load(archive, "llama", "cache/huggingface/datasets/wikitext", split="train")
fs    = load(archive, "dlrm", "data", kind="fs"); torch.load(fs.open("x.pt"))
```

The Arrow and Parquet loaders default to `memory="mmap"`, so tables are
zero-copy views of the blob file, like `load_from_disk`. Optional
dependencies: `pip install cherrybin[loaders]` (or `[torch]`, `[hf]`,
`[vision]`).

## Development

```bash
make install   # editable install with dev dependencies
make test      # pytest
make lint      # ruff
```

## License

BSD-3-Clause
