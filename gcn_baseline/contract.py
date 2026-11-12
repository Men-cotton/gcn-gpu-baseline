"""Portable bundle validation and independent original-occurrence FP64 oracle."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

REFERENCES = ("projection1", "pre", "hidden", "projection2", "logits")
REQUIRED = {"x", "w0", "w1", "src", "dst", "coeff", "a_indptr", "a_indices", "a_values",
            "labels", "train_indices", "validation_indices"} | {"ref_" + x for x in REFERENCES}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(a):
    """Keep original duplicate edge occurrences; no packed-WSE decoder is used."""
    x, w0, w1 = (a[k].astype(np.float64) for k in ("x", "w0", "w1"))
    src, dst, coeff = a["src"], a["dst"], a["coeff"].astype(np.float64)
    def aggregate(z):
        out = np.zeros((len(x), z.shape[1]), dtype=np.float64)
        np.add.at(out, dst, coeff[:, None] * z[src])
        return out
    z1 = x @ w0
    pre = aggregate(z1)
    hidden = np.maximum(pre, 0)
    z2 = hidden @ w1
    return dict(projection1=z1, pre=pre, hidden=hidden, projection2=z2, logits=aggregate(z2))


def validate_shapes(a):
    if not REQUIRED.issubset(a):
        raise ValueError("bundle missing tensors: " + str(sorted(REQUIRED - a.keys())))
    x, w0, w1 = (a[k] for k in ("x", "w0", "w1"))
    if x.ndim != 2 or w0.ndim != 2 or w1.ndim != 2 or x.shape[1] != w0.shape[0] or w0.shape[1] != w1.shape[0]:
        raise ValueError("incompatible model dimensions")
    n, f = x.shape
    h, o = w1.shape
    for name in ("x", "w0", "w1", "coeff", "a_values"):
        if a[name].dtype != np.float32 or not np.isfinite(a[name]).all():
            raise ValueError(name + " must be finite FP32")
    for name in ("src", "dst", "a_indptr", "a_indices", "labels", "train_indices", "validation_indices"):
        if a[name].dtype != np.int64 or a[name].ndim != 1:
            raise ValueError(name + " must be int64 vector")
    if not (a["src"].shape == a["dst"].shape == a["coeff"].shape):
        raise ValueError("edge occurrence shapes differ")
    for name in ("src", "dst", "a_indices", "train_indices", "validation_indices"):
        if np.any(a[name] < 0) or np.any(a[name] >= n):
            raise ValueError(name + " outside node range")
    if a["labels"].shape != (n,) or np.any(a["labels"] < -1) or np.any(a["labels"] >= o):
        raise ValueError("invalid labels")
    for name in ("train_indices", "validation_indices"):
        if len(np.unique(a[name])) != len(a[name]):
            raise ValueError("duplicate split indices")
    if np.any(a["labels"][np.r_[a["train_indices"], a["validation_indices"]]] < 0):
        raise ValueError("evaluated nodes require labels")
    if np.intersect1d(a["train_indices"], a["validation_indices"]).size:
        raise ValueError("overlapping train/validation splits")
    p, c, v = (a[k] for k in ("a_indptr", "a_indices", "a_values"))
    if p.shape != (n + 1,) or p[0] != 0 or p[-1] != len(c) or c.shape != v.shape or np.any(np.diff(p) < 0):
        raise ValueError("invalid CSR")
    order = np.argsort(a["dst"], kind="stable")
    if not np.array_equal(c, a["src"][order]) or not np.array_equal(v, a["coeff"][order]) or not np.array_equal(np.diff(p), np.bincount(a["dst"], minlength=n)):
        raise ValueError("CSR differs from original ordered occurrences")
    for name, width in zip(REFERENCES, (h, h, h, o, o)):
        r = a["ref_" + name]
        if r.dtype != np.float64 or r.shape != (n, width) or not np.isfinite(r).all():
            raise ValueError("invalid reference " + name)


def load_bundle(directory):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    tensor_path = directory / "tensors.npz"
    if manifest_path.stat().st_size > 1 << 20 or tensor_path.stat().st_size > 128 << 20:
        raise ValueError("bundle exceeds bounded input size")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "matched-gcn-bundle-v1":
        raise ValueError("unsupported bundle schema")
    if manifest["files"]["tensors.npz"] != sha256(tensor_path):
        raise ValueError("tensor archive digest mismatch")
    import zipfile
    with zipfile.ZipFile(tensor_path) as archive:
        if len(archive.infolist()) > 64 or sum(i.file_size for i in archive.infolist()) > 256 << 20:
            raise ValueError("expanded tensor archive exceeds bound")
    with np.load(tensor_path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    if set(manifest["tensors"]) != set(arrays):
        raise ValueError("tensor inventory mismatch")
    for key, value in arrays.items():
        spec = manifest["tensors"][key]
        if (spec["dtype"] != value.dtype.str or spec["shape"] != list(value.shape)
                or spec["sha256"] != hashlib.sha256(value.tobytes(order="C")).hexdigest()):
            raise ValueError("tensor identity mismatch: " + key)
    validate_shapes(arrays)
    policy = manifest["validation"]
    if (policy.get("atol"), policy.get("rtol"), policy.get("relative_floor")) != (2e-5, 2e-4, 1e-12):
        raise ValueError("numerical tolerances differ from fixed comparison contract")
    if type(policy.get("full_graph")) is not bool:
        raise ValueError("full_graph must be boolean")
    model = manifest["model"]
    dimensions = dict(nodes=len(arrays["x"]), features=arrays["x"].shape[1],
                      hidden=arrays["w0"].shape[1], classes=arrays["w1"].shape[1])
    if any(model.get(k) != v for k, v in dimensions.items()) or model.get("precision") != "float32" or model.get("bias") is not False or model.get("layers") != 2:
        raise ValueError("model metadata differs from fixed two-layer FP32 operands")
    if policy["full_graph"] and (dimensions != dict(nodes=2708, features=1433, hidden=16, classes=7)
            or len(arrays["coeff"]) != 13264 or len(arrays["validation_indices"]) != 500):
        raise ValueError("full-Cora scope does not match dimensions/edges/validation split")
    expected = reference(arrays)
    for key, value in expected.items():
        if not np.allclose(value, arrays["ref_" + key], atol=1e-12, rtol=1e-12):
            raise ValueError("saved reference differs from original-occurrence FP64: " + key)
    return manifest, arrays


def errors(actual, expected, *, atol=2e-5, rtol=2e-4, floor=1e-12):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("invalid output tensor")
    delta = np.abs(actual - expected)
    return dict(max_abs=float(delta.max(initial=0)),
                max_relative_floor=float((delta / np.maximum(np.abs(expected), floor)).max(initial=0)),
                relative_floor=floor,
                relative_l2=float(np.linalg.norm(delta) / max(np.linalg.norm(expected), floor)),
                allclose=bool(np.all(delta <= atol + rtol * np.abs(expected))))


def audit(actual, arrays, manifest):
    policy = manifest["validation"]
    tensors = {key: errors(actual[key], arrays["ref_" + key], atol=policy["atol"],
                          rtol=policy["rtol"], floor=policy["relative_floor"]) for key in REFERENCES}
    predicted = np.argmax(actual["logits"], axis=1)
    reference_predicted = np.argmax(arrays["ref_logits"], axis=1)
    mismatches = int(np.count_nonzero(predicted != reference_predicted))
    indices = arrays["validation_indices"]
    correct = int(np.count_nonzero(predicted[indices] == arrays["labels"][indices]))
    report = dict(passed=all(v["allclose"] for v in tensors.values()) and mismatches == 0,
                  tensors=tensors, argmax_mismatches=mismatches,
                  validation_accuracy=(correct / len(indices) if len(indices) and policy["full_graph"] else None),
                  validation_correct=(correct if policy["full_graph"] else None),
                  validation_count=len(indices), validation_scope=policy["scope"])
    return report
