"""Resident FP32 full-graph batches with a distinct retained output slot per request."""
from __future__ import annotations

import operator

import numpy as np
from scipy import sparse

from .run import forward, prepare_cpu


def result_keys(request_ids, vertices):
    """One unsigned integer identifies a whole class vector for an original vertex."""
    ids = [operator.index(value) for value in request_ids]
    if (vertices < 1 or not ids or min(ids) < 0 or max(ids) > 0xffffffff
            or len(set(ids)) != len(ids)):
        raise ValueError("expected vertices and distinct uint32 request IDs")
    bits = (vertices - 1).bit_length()
    largest_key = (max(ids) << bits) | (vertices - 1)
    if largest_key > np.iinfo(np.uint64).max:
        raise ValueError("request and vertex IDs exceed the 64-bit key range")
    dtype = np.uint32 if largest_key <= np.iinfo(np.uint32).max else np.uint64
    return (np.array(ids, dtype=dtype)[:, None] << bits) | np.arange(vertices, dtype=dtype)


def input_gains(request_id, features):
    """Each bit doubles the Cora feature columns with that index modulo 32."""
    groups = np.arange(features, dtype=np.uint32) & 31
    return (1 + ((np.uint32(request_id) >> groups) & 1)).astype(np.float32)


def expected_logits(arrays, request_id, original_features=None):
    # Independent FP64 feature projection and original COO graph occurrences.
    # Neither the block-diagonal matrices nor the batch's slot order enter here.
    vertices = len(arrays["x"])
    if original_features is None:
        original_features = sparse.csr_matrix(arrays["x"], dtype=np.float64)
    columns = np.arange(original_features.shape[1])
    doubled = (int(request_id) >> (columns % 32)) & 1
    w0 = arrays["w0"].astype(np.float64) * (1 + doubled[:, None])
    projected = original_features @ w0
    src, dst = arrays["src"], arrays["dst"]
    coeff = arrays["coeff"].astype(np.float64)[:, None]

    def aggregate(values):
        result = np.zeros((vertices, values.shape[1]), dtype=np.float64)
        np.add.at(result, dst, coeff * values[src])
        return result

    hidden = np.maximum(aggregate(projected), 0)
    return aggregate(hidden @ arrays["w1"].astype(np.float64))


def audit_rows(arrays, manifest, request_ids, keys, logits):
    """Check an unordered collection of (packed ID, full logits vector) records."""
    vertices, classes = len(arrays["x"]), arrays["w1"].shape[1]
    ordered_ids = sorted(request_ids)
    expected_keys = result_keys(ordered_ids, vertices)
    if keys.dtype.kind != "u" or keys.size != expected_keys.size:
        raise ValueError("invalid keys or incomplete vertex count")
    if logits.dtype != np.float32 or logits.shape != (*keys.shape, classes):
        raise ValueError("incomplete FP32 logits vectors")
    flat_keys = keys.ravel()
    rows = logits.reshape(-1, classes)
    if not np.array_equal(flat_keys, expected_keys.ravel()):
        order = np.argsort(flat_keys)
        if not np.array_equal(flat_keys[order], expected_keys.ravel()):
            raise ValueError("missing, duplicate or unexpected request/vertex key")
        rows = rows[order]

    policy = manifest["validation"]
    max_abs = 0.0
    original_features = sparse.csr_matrix(arrays["x"], dtype=np.float64)
    for index, request_id in enumerate(ordered_ids):
        expected = expected_logits(arrays, request_id, original_features)
        actual = rows[index * vertices:(index + 1) * vertices]
        delta = np.abs(actual - expected)
        close = np.isfinite(actual) & (delta <= policy["atol"] + policy["rtol"] * np.abs(expected))
        if not close.all():
            vertex, cls = np.argwhere(~close)[0]
            raise ValueError(f"request {request_id}, vertex {vertex}, class {cls}: "
                             f"received {actual[vertex, cls]}, expected {expected[vertex, cls]}")
        max_abs = max(max_abs, float(delta.max()))
        disagree = np.flatnonzero(np.argmax(actual, axis=1) != np.argmax(expected, axis=1))
        if disagree.size:
            raise ValueError(f"argmax differs for request {request_id}, vertex {disagree[0]}")
    return dict(passed=True, requests=len(ordered_ids), vertex_rows=int(keys.size),
                logits=int(logits.size), max_abs=max_abs, argmax_mismatches=0,
                vertex_bits=(vertices - 1).bit_length(), key_dtype=keys.dtype.name,
                atol=policy["atol"], rtol=policy["rtol"])


def _cpu_csr(tensor):
    return sparse.csr_matrix((tensor.values().numpy(), tensor.col_indices().numpy(),
                              tensor.crow_indices().numpy()), shape=tuple(tensor.shape))


def _device_csr(torch, matrix, device):
    tensor = torch.sparse_csr_tensor(torch.from_numpy(matrix.indptr),
                                     torch.from_numpy(matrix.indices),
                                     torch.from_numpy(matrix.data), size=matrix.shape)
    return tensor.to(device)


class ResidentWindow:
    """Each batch has a disjoint device output range. Dispatch once, drain once."""

    def __init__(self, torch, arrays, manifest, device, request_ids, batch_size):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.torch = torch
        self.device = torch.device(device)
        self.arrays = arrays
        self.manifest = manifest
        self.ids = tuple(map(operator.index, request_ids))
        vertices = len(arrays["x"])
        self.keys = result_keys(self.ids, vertices)
        self.batches = []
        self.state = "ready"
        cpu = prepare_cpu(torch, arrays)
        features = _cpu_csr(cpu["x"])
        adjacency = _cpu_csr(cpu["a"])
        weights = {name: cpu[name].to(self.device) for name in ("w0", "w1")}
        by_size = {}
        for offset in range(0, len(self.ids), batch_size):
            ids = self.ids[offset:offset + batch_size]
            count = len(ids)
            if count not in by_size:
                blocks = sparse.block_diag([adjacency] * count, format="csr")
                by_size[count] = _device_csr(torch, blocks, self.device)
            inputs = []
            for request_id in ids:
                scaled = features.copy()
                scaled.data *= input_gains(request_id, features.shape[1])[scaled.indices]
                inputs.append(scaled)
            stacked = sparse.vstack(inputs, format="csr")
            operands = dict(x=_device_csr(torch, stacked, self.device), a=by_size[count], **weights)
            self.batches.append((slice(offset, offset + count), operands))

        self.outputs = torch.full((len(self.ids), vertices, arrays["w1"].shape[1]), float("nan"),
                                  dtype=torch.float32, device=self.device)
        if self.device.type == "cuda":
            self.begin = torch.cuda.Event(enable_timing=True)
            self.end = torch.cuda.Event(enable_timing=True)
            stream = torch.cuda.current_stream(self.device)
            self.begin.record(stream)
            self.end.record(stream)
            self.end.synchronize()

    def warmup(self, repeats):
        if self.state != "ready" or repeats < 0:
            raise ValueError("warmup requires a fresh window and nonnegative repeats")
        with self.torch.inference_mode():
            for i in range(repeats):
                _, tensors = self.batches[i % len(self.batches)]
                forward(self.torch, tensors)
        if self.device.type == "cuda":
            self.torch.cuda.current_stream(self.device).synchronize()
        # Warmup never writes a timed slot. A missing timed write stays NaN.

    def dispatch(self):
        if self.state != "ready":
            raise RuntimeError("a resident window can be dispatched only once")
        self.state = "dispatched"
        if self.device.type == "cuda":
            stream = self.torch.cuda.current_stream(self.device)
            self.begin.record(stream)
        with self.torch.inference_mode():
            for slot, tensors in self.batches:
                target = self.outputs[slot]
                logits = forward(self.torch, tensors)["logits"]
                target.copy_(logits.view_as(target))
        if self.device.type == "cuda":
            self.end.record(stream)

    def synchronize(self):
        if self.state != "dispatched":
            raise RuntimeError("synchronize requires a dispatched window")
        elapsed_ms = None
        if self.device.type == "cuda":
            self.end.synchronize()
            elapsed_ms = self.begin.elapsed_time(self.end)
        self.state = "complete"
        return elapsed_ms

    def collect(self):
        if self.state != "complete":
            raise RuntimeError("collect requires a completed window")
        # Fixed output slots encode ownership without any extra GPU-to-host ID stream.
        logits = self.outputs.detach().cpu().numpy()
        report = audit_rows(self.arrays, self.manifest, self.ids, self.keys, logits)
        return self.keys, logits, report


def prepare_window(torch, arrays, manifest, device, request_ids, batch_size):
    return ResidentWindow(torch, arrays, manifest, device, request_ids, batch_size)
