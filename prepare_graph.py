"""Prepare full-graph inputs for the Cora GCN or ogbn-arxiv GraphSAGE."""
import argparse
import errno
import gzip
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from gcn_baseline.bundles import file_hash, verify_bundle

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
DATA = ROOT / "data"
SOURCE = "https://raw.githubusercontent.com/tkipf/pygcn/1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora"


def download_cora(directory, manifest):
    for name in ("cora.content", "cora.cites"):
        path = directory / name
        with urlopen(f"{SOURCE}/{name}", timeout=60) as response, path.open("wb") as output:
            shutil.copyfileobj(response, output)
        expected = manifest["provenance"]["source_sha256"]["models/gcn/data/cora/" + name]
        if file_hash(path) != expected:
            raise ValueError(f"downloaded {name} differs from the frozen Cora corpus")


def build_cora(directory, manifest):
    download_cora(directory, manifest)
    rows = [row.split() for row in (directory / "cora.content").read_bytes().splitlines()]
    node = {row[0]: i for i, row in enumerate(rows)}
    _, labels = np.unique([row[-1] for row in rows], return_inverse=True)
    x = np.array([row[1:-1] for row in rows], dtype=np.float32)
    x /= np.maximum(x.sum(axis=1, keepdims=True), 1)

    pairs = set()
    for line in (directory / "cora.cites").read_bytes().splitlines():
        a, b = (node[key] for key in line.split())
        if a != b:
            pairs.add((min(a, b), max(a, b)))
    edges = np.array(sorted(pairs), dtype=np.int64)
    loops = np.arange(len(node), dtype=np.int64)
    src = np.concatenate((edges[:, 0], edges[:, 1], loops))
    dst = np.concatenate((edges[:, 1], edges[:, 0], loops))
    degree = np.bincount(dst)
    coeff = (1 / np.sqrt(degree[src] * degree[dst])).astype(np.float32)
    order = np.argsort(dst, kind="stable")
    # Preserve the original NPZ member order as well as the tensor values.
    with np.load(FIXTURES / "cora" / "frozen.npz", allow_pickle=False) as frozen:
        np.savez_compressed(directory / "tensors.npz", x=x, w0=frozen["w0"], w1=frozen["w1"],
                            src=src, dst=dst, coeff=coeff, a_indptr=np.r_[0, np.cumsum(degree)],
                            a_indices=src[order], a_values=coeff[order], labels=labels,
                            **{k: frozen[k] for k in frozen.files if k not in ("w0", "w1")})


def build_arxiv(directory, manifest):
    from scipy.sparse import csr_matrix

    archive = directory / "arxiv.zip"
    url = "https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip"
    with urlopen(url, timeout=120) as response, archive.open("wb") as output:
        shutil.copyfileobj(response, output)
    if file_hash(archive) != manifest["archive_sha256"]:
        raise ValueError("unexpected official ogbn-arxiv archive")

    with ZipFile(archive) as data:
        def csv(member, dtype):
            with data.open(f"arxiv/{member}.csv.gz") as compressed:
                with gzip.open(compressed, "rb") as stream:
                    return np.loadtxt(stream, dtype=dtype, delimiter=",")

        # Match the column-major feature matrix used in the original PyG capture.
        np.save(directory / "x.npy", np.asfortranarray(csv("raw/node-feat", np.float32)))
        np.save(directory / "labels.npy", csv("raw/node-label", np.int64))
        for split in ("train", "valid", "test"):
            np.save(directory / f"{split}.npy", csv(f"split/time/{split}", np.int64))

        src, dst = csv("raw/edge", np.int32).T
        nodes = manifest["shape"][0]
        adj = csr_matrix((np.ones(len(src), np.uint8), (dst, src)), shape=(nodes, nodes))
        adj = adj.maximum(adj.T)
        adj.sort_indices()
        np.save(directory / "ptr.npy", adj.indptr)
        np.save(directory / "index.npy", adj.indices)

    shutil.copyfile(FIXTURES / "arxiv" / "weights.npz", directory / "weights.npz")
    archive.unlink()


def prepare(graph):
    bundle = DATA / graph
    frozen = FIXTURES / graph / "manifest.json"
    expected = file_hash(frozen)
    if bundle.exists():
        verify_bundle(bundle, expected)
        return bundle

    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=bundle.parent) as tmp:
        stage = Path(tmp) / graph
        stage.mkdir()
        builder = {"cora": build_cora, "arxiv": build_arxiv}[graph]
        builder(stage, json.loads(frozen.read_text()))
        shutil.copyfile(frozen, stage / "manifest.json")
        verify_bundle(stage, expected)
        try:
            stage.rename(bundle)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            verify_bundle(bundle, expected)
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", choices=("cora", "arxiv"), nargs="?", default="cora")
    print(prepare(parser.parse_args().graph))
