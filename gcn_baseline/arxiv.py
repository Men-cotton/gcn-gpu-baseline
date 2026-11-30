"""Whole ogbn-arxiv GraphSAGE on the original node order and frozen checkpoint."""
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
import torch
import torch_geometric
from torch_geometric.nn import SAGEConv

from .bundles import file_hash, verify_bundle
from .contract import errors
from .run import configure_precision, source_identity


def reference(data, weights):
    """FP64 mean aggregation from canonical CSR, including zero-degree rows."""
    x = data["x"].astype(np.float64)
    ptr, index = data["ptr"], data["index"]
    adj = csr_matrix((np.ones(len(index)), index, ptr), shape=(len(x), len(x)))
    degree = np.maximum(np.diff(ptr), 1)[:, None]
    w = {key: value.astype(np.float64) for key, value in weights.items()}
    h = np.maximum(x @ w["root0.weight"].T + (adj @ (x @ w["neigh0.weight"].T)) / degree
                   + w["neigh0.bias"], 0)
    logits = h @ w["root1.weight"].T + ((adj @ h) / degree) @ w["neigh1.weight"].T + w["neigh1.bias"]
    return h, logits


def operators(data, weights, device):
    x = torch.from_numpy(data["x"]).to(device)
    ptr = torch.from_numpy(data["ptr"]).to(device)
    index = torch.from_numpy(data["index"]).to(device)
    adj = torch.sparse_csr_tensor(ptr, index, torch.ones(len(index), device=device),
                                  size=(len(x), len(x)), device=device)
    inv = torch.from_numpy((1 / np.maximum(np.diff(data["ptr"]), 1)).astype(np.float32)).to(device)[:, None]
    w = {k: torch.from_numpy(v).to(device) for k, v in weights.items()}
    layers = []
    for i in range(2):
        out_dim, in_dim = w[f"root{i}.weight"].shape
        layer = SAGEConv(in_dim, out_dim, aggr="mean").to(device).eval()
        layer.load_state_dict({"lin_l.weight": w[f"neigh{i}.weight"], "lin_l.bias": w[f"neigh{i}.bias"],
                               "lin_r.weight": w[f"root{i}.weight"]})
        layers.append(layer)

    def pyg_first():
        return layers[0](x, adj).relu_()

    def pyg_second(h):
        return layers[1](h, adj)

    def factored_first():
        mean = torch.sparse.mm(adj, x @ w["neigh0.weight"].T) * inv
        return (mean + w["neigh0.bias"] + x @ w["root0.weight"].T).relu_()

    def factored_second(h):
        mean = torch.sparse.mm(adj, h) * inv
        return h @ w["root1.weight"].T + mean @ w["neigh1.weight"].T + w["neigh1.bias"]

    return {"pyg": (pyg_first, pyg_second), "projection_first": (factored_first, factored_second)}


def validate(h, logits, refs, data, expected_correct):
    checks = {k: errors(value, expected) for k, value, expected in
              zip(("hidden", "logits"), (h, logits), refs)}
    pred = logits.argmax(1)
    mismatches = int(np.count_nonzero(pred != refs[1].argmax(1)))
    splits = {s: {"correct": int(np.count_nonzero(pred[data[s]] == data["labels"][data[s]])),
                  "count": len(data[s])} for s in expected_correct}
    passed = (mismatches == 0 and all(v["allclose"] and v["relative_l2"] <= 3e-5 for v in checks.values())
              and all(splits[s]["correct"] == count for s, count in expected_correct.items()))
    return dict(passed=passed, tensors=checks, argmax_mismatches=mismatches, splits=splits)


@torch.inference_mode()
def measure(args, result, output):
    bundle = Path(args.bundle)
    pinned = Path(__file__).resolve().parents[1] / "fixtures/arxiv/manifest.json"
    digest = args.expected_manifest or file_hash(pinned)
    manifest = verify_bundle(bundle, digest)
    if manifest["schema"] != "matched-arxiv-graphsage-v1":
        raise ValueError("expected an ogbn-arxiv GraphSAGE bundle")
    result.update(bundle_manifest_sha256=digest, bundle_files=manifest["files"],
                  dataset=manifest["dataset"], shape=manifest["shape"], training=manifest["training"])
    data = {Path(name).stem: np.load(bundle / name, allow_pickle=False) for name in manifest["files"]
            if name.endswith(".npy")}
    with np.load(bundle / "weights.npz", allow_pickle=False) as checkpoint:
        weights = dict(checkpoint)
    cuda = args.device == "cuda"
    torch.set_num_threads(1)
    policy = configure_precision(torch)
    device = torch.device("cuda:0" if cuda else "cpu")
    name = torch.cuda.get_device_name(device) if cuda else "CPU"
    if cuda and args.require_device not in name:
        raise ValueError(f"required {args.require_device}, found {name}")
    result["device"] = dict(type=args.device, name=name, precision_policy=policy,
                            torch=torch.__version__, cuda=torch.version.cuda, pyg=torch_geometric.__version__)
    refs = reference(data, weights)
    ops = operators(data, weights, device)
    stats = {k: dict(resident_host_completion_ms=[], whole_device_ms=[] if cuda else None,
                     stages_device_ms=[], validation=[]) for k in ops}
    result.update(variants=stats, warmup=args.warmup, repeats=args.repeats, profile_repeats=args.profile_repeats)
    for first, second in ops.values():
        for _ in range(args.warmup):
            second(first())
    if cuda:
        # Create and materialize the timing events outside the measurement window.
        begin, mid, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        for mark in (begin, mid, end):
            mark.record()
        end.synchronize()
    variants = tuple(ops)
    for i in range(args.repeats):
        # Alternate the order to avoid systematically measuring one implementation first.
        for variant in (variants if i % 2 == 0 else reversed(variants)):
            first, second = ops[variant]
            record = stats[variant]
            if cuda:
                begin.record()
            start = time.perf_counter_ns()
            h = first()
            logits = second(h)
            if cuda:
                end.record()
                end.synchronize()
            record["resident_host_completion_ms"].append((time.perf_counter_ns() - start) / 1e6)
            if cuda:
                record["whole_device_ms"].append(begin.elapsed_time(end))
            h_cpu, logits_cpu = h.cpu().numpy(), logits.cpu().numpy()
            check = validate(h_cpu, logits_cpu, refs, data, manifest["correct"])
            record["validation"].append(check)
            if not check["passed"]:
                raise ValueError(f"{variant} failed the full-graph numerical gate at repetition {i}")
            if i == args.repeats - 1:
                path = output / f"{variant}-outputs.npz"
                np.savez(path, hidden=h_cpu, logits=logits_cpu)
                record["outputs_sha256"] = file_hash(path)
    if cuda:
        for variant, (first, second) in ops.items():
            for _ in range(args.profile_repeats):
                begin.record()
                h = first()
                mid.record()
                logits = second(h)
                end.record()
                end.synchronize()
                stats[variant]["stages_device_ms"].append(dict(layer1_relu=begin.elapsed_time(mid),
                                                              layer2=mid.elapsed_time(end)))
                if not validate(h.cpu().numpy(), logits.cpu().numpy(), refs, data, manifest["correct"])["passed"]:
                    raise ValueError(f"{variant} failed the profiled numerical gate")


def run_arxiv(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = dict(schema="matched-arxiv-graphsage-result-v1", status="started", source=source_identity(),
                  command=sys.argv, hostname=platform.node(), scheduler_job_id=os.environ.get("PBS_JOBID"))
    path = output / "result.json"
    try:
        measure(args, result, output)
        result["status"] = "complete"
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path)
    return 0
