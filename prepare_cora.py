"""Download Cora and rebuild the frozen full-graph inference bundle."""
import errno
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np

from gcn_baseline.contract import sha256

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures" / "cora"
BUNDLE = ROOT / "data" / "cora"
SOURCE = "https://raw.githubusercontent.com/tkipf/pygcn/1600b5b748b3976413d1e307540ccc62605b4d6d/data/cora"


def download(directory, manifest):
    for name in ("cora.content", "cora.cites"):
        path = directory / name
        with urlopen(f"{SOURCE}/{name}", timeout=60) as response, path.open("wb") as output:
            shutil.copyfileobj(response, output)
        expected = manifest["provenance"]["source_sha256"]["models/gcn/data/cora/" + name]
        if sha256(path) != expected:
            raise ValueError(f"downloaded {name} differs from the frozen Cora corpus")


def build_tensors(directory):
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
    with np.load(FIXTURES / "frozen.npz", allow_pickle=False) as frozen:
        np.savez_compressed(directory / "tensors.npz", x=x, w0=frozen["w0"], w1=frozen["w1"],
                            src=src, dst=dst, coeff=coeff, a_indptr=np.r_[0, np.cumsum(degree)],
                            a_indices=src[order], a_values=coeff[order], labels=labels,
                            **{k: frozen[k] for k in frozen.files if k not in ("w0", "w1")})


def verify(directory, expected):
    if (directory / "manifest.json").read_bytes() != (FIXTURES / "manifest.json").read_bytes():
        raise ValueError(f"unexpected Cora manifest in {directory}")
    if sha256(directory / "tensors.npz") != expected:
        raise ValueError(f"unexpected Cora tensor archive in {directory}")


def prepare():
    manifest = json.loads((FIXTURES / "manifest.json").read_text())
    expected = manifest["files"]["tensors.npz"]
    if BUNDLE.exists():
        verify(BUNDLE, expected)
        return BUNDLE

    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=BUNDLE.parent) as tmp:
        stage = Path(tmp) / "cora"
        stage.mkdir()
        download(stage, manifest)
        build_tensors(stage)
        shutil.copyfile(FIXTURES / "manifest.json", stage / "manifest.json")
        verify(stage, expected)
        try:
            stage.rename(BUNDLE)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            verify(BUNDLE, expected)
    return BUNDLE


if __name__ == "__main__":
    print(prepare())
