"""Eager FP32 same-input GCN; complete intervals and diagnostic stages are separate."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from .contract import audit, load_bundle, sha256

STAGES = ("projection1", "aggregation1", "relu", "projection2", "aggregation2")


def configure_precision(torch):
    # Never mix the new and deprecated precision APIs in one process.
    if hasattr(torch.backends, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        return "fp32_precision=ieee"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return "allow_tf32=False; float32_matmul_precision=highest"


def prepare_cpu(torch, a):
    # Canonicalization is preprocessing. Cora has no duplicate graph entries.
    # The FP64 oracle continues to use original occurrences even for adversarial cases.
    x = torch.from_numpy(a["x"]).to_sparse_csr()
    indices = torch.from_numpy(np.stack((a["dst"], a["src"])))
    graph = torch.sparse_coo_tensor(indices, torch.from_numpy(a["coeff"]),
                                    (len(a["x"]), len(a["x"]))).coalesce().to_sparse_csr()
    return dict(x=x, a=graph, w0=torch.from_numpy(a["w0"]), w1=torch.from_numpy(a["w1"]))


def forward(torch, t, marks=None):
    if marks:
        marks[0].record()
    z1 = torch.sparse.mm(t["x"], t["w0"])
    if marks:
        marks[1].record()
    pre = torch.sparse.mm(t["a"], z1)
    if marks:
        marks[2].record()
    hidden = torch.relu(pre)
    if marks:
        marks[3].record()
    z2 = torch.mm(hidden, t["w1"])
    if marks:
        marks[4].record()
    logits = torch.sparse.mm(t["a"], z2)
    if marks:
        marks[5].record()
    return dict(projection1=z1, pre=pre, hidden=hidden, projection2=z2, logits=logits)


def host_arrays(outputs):
    return {key: value.detach().cpu().numpy().copy() for key, value in outputs.items()}


def source_identity():
    root = Path(__file__).resolve().parents[1]
    files = {str(p.relative_to(root)): sha256(p) for p in sorted((root / "gcn_baseline").glob("*.py"))}
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                                  capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    return dict(git_revision=revision, files=files)


def run(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = dict(schema="matched-gcn-gpu-result-v1", status="started", validation=None,
                  source=source_identity(), command=sys.argv, hostname=platform.node(),
                  scheduler_job_id=os.environ.get("PBS_JOBID"),
                  bundle_manifest_sha256=sha256(Path(args.bundle) / "manifest.json"),
                  bundle_tensors_sha256=sha256(Path(args.bundle) / "tensors.npz"))
    def save():
        (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    save()
    try:
        setup = {}
        start = time.perf_counter_ns()
        manifest, arrays = load_bundle(args.bundle)
        if args.expected_manifest and args.expected_manifest != result["bundle_manifest_sha256"]:
            raise ValueError("bundle changed after submission")
        setup["bundle_load_and_fp64_oracle"] = (time.perf_counter_ns() - start) / 1e6
        result["model"] = manifest["model"]
        result["bundle_provenance"] = manifest.get("provenance", {})
        start = time.perf_counter_ns()
        import torch
        setup["torch_import"] = (time.perf_counter_ns() - start) / 1e6
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        precision = configure_precision(torch)
        device = torch.device("cuda:0" if args.device == "cuda" else args.device)
        cuda = device.type == "cuda"
        if cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; refusing CPU fallback")
        start = time.perf_counter_ns()
        if cuda:
            torch.cuda.set_device(device)
            torch.cuda.init()
            torch.cuda.synchronize()
            props = torch.cuda.get_device_properties(device)
            if args.require_device and args.require_device not in props.name:
                raise RuntimeError("required device " + args.require_device + "; found " + props.name)
            result["device"] = dict(type="cuda", name=props.name, total_memory_bytes=props.total_memory,
                                    multiprocessor_count=props.multi_processor_count,
                                    capability=list(torch.cuda.get_device_capability(device)))
        else:
            result["device"] = dict(type="cpu", name=platform.processor() or "CPU")
        result["device"].update(torch=torch.__version__, cuda=torch.version.cuda,
                                 precision_policy=precision, threads=1)
        setup["cuda_init"] = (time.perf_counter_ns() - start) / 1e6 if cuda else None
        start = time.perf_counter_ns()
        cpu_tensors = prepare_cpu(torch, arrays)
        setup["preprocess"] = (time.perf_counter_ns() - start) / 1e6
        result["representation"] = dict(x="CSR FP32", adjacency="coalesced CSR FP32",
            edge_occurrences=len(arrays["coeff"]), canonical_edges=cpu_tensors["a"]._nnz(),
            duplicate_policy="sum duplicate COO entries in FP32 during CPU preprocessing",
            operation_order="A(XW0), ReLU, A(HW1); no bias; no autocast; eager PyTorch",
            intermediates="GPU resident; host reads outside resident timing for correctness")
        start = time.perf_counter_ns()
        tensors = {key: value.to(device) for key, value in cpu_tensors.items()}
        if cuda:
            torch.cuda.synchronize()
        setup["h2d"] = (time.perf_counter_ns() - start) / 1e6 if cuda else None
        timing = dict(setup_host_ms=setup, whole_device_ms=[] if cuda else None,
                      resident_host_completion_ms=[], output_complete_host_ms=[],
                      diagnostic_d2h_host_ms=[], synchronization_wait_host_ms=[],
                      stages_device_ms={key: [] for key in STAGES} if cuda else None,
                      profiled_whole_device_ms=[] if cuda else None,
                      warmup=args.warmup, repeats=args.repeats, profile_repeats=args.profile_repeats,
                      boundaries={
                          "whole_device_ms": "CUDA start event before first projection to end event after final aggregation; end synchronized; device stream interval includes eager launch gaps",
                          "resident_host_completion_ms": "host before forward until end-event synchronization completes; includes eager launch/control and overlaps whole_device_ms",
                          "output_complete_host_ms": "separate repeats: host before forward until complete logits copied to CPU; input already resident",
                          "stages_device_ms": "separate diagnostic repeats; adjacent events on one stream, no synchronization between stages; no sum of stage medians used as primary total",
                          "synchronization_wait_host_ms": "host wait for end event, subset of resident host window; overlaps device work, never added to it",
                          "diagnostic_d2h_host_ms": "all five tensors read after resident completion; excluded from resident interval",
                          "setup_host_ms": "one-time host windows; import, CPU preprocessing and initial uploads separate; no queue wait measurement"})
        result["timing"] = timing
        with torch.inference_mode():
            first = host_arrays(forward(torch, tensors))
            result["validation"] = audit(first, arrays, manifest)
            if not result["validation"]["passed"]:
                raise RuntimeError("initial numerical gate failed; timing not admitted")
            start = time.perf_counter_ns()
            for _ in range(args.warmup):
                forward(torch, tensors)
            if cuda:
                torch.cuda.synchronize()
            setup["warmup"] = (time.perf_counter_ns() - start) / 1e6
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
                result["memory"] = dict(resident_allocated_bytes=torch.cuda.memory_allocated(device),
                                         resident_reserved_bytes=torch.cuda.memory_reserved(device))
            else:
                result["memory"] = dict(resident_allocated_bytes=None, resident_reserved_bytes=None)
            result["repeated_validation"] = []
            for iteration in range(args.repeats):
                if cuda:
                    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    # Materialize events before the measured interval.
                    begin.record(); end.record(); end.synchronize()
                    begin.record()
                start = time.perf_counter_ns()
                values = forward(torch, tensors)
                sync_start = time.perf_counter_ns()
                if cuda:
                    end.record()
                    end.synchronize()
                done = time.perf_counter_ns()
                timing["resident_host_completion_ms"].append((done - start) / 1e6)
                timing["synchronization_wait_host_ms"].append((done - sync_start) / 1e6 if cuda else 0.0)
                if cuda:
                    timing["whole_device_ms"].append(begin.elapsed_time(end))
                start = time.perf_counter_ns()
                actual = host_arrays(values)
                timing["diagnostic_d2h_host_ms"].append((time.perf_counter_ns() - start) / 1e6)
                check = audit(actual, arrays, manifest)
                result["repeated_validation"].append(dict(iteration=iteration, **check,
                    logits_sha256=hashlib.sha256(actual["logits"].tobytes()).hexdigest()))
                if not check["passed"]:
                    raise RuntimeError("repeated inference numerical gate failed at " + str(iteration))
                del values
            if cuda:
                result["memory"].update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    scope="PyTorch allocator high-water during resident repeated forward and post-completion validation copies; excludes driver allocations")
            else:
                result["memory"].update(peak_allocated_bytes=None, peak_reserved_bytes=None, scope="GPU allocator unavailable on CPU")
            # These complete-output samples are a different measurement cohort.
            for _ in range(args.repeats):
                start = time.perf_counter_ns()
                values = forward(torch, tensors)
                copied = values["logits"].cpu().numpy().copy()
                timing["output_complete_host_ms"].append((time.perf_counter_ns() - start) / 1e6)
                if not np.allclose(copied, arrays["ref_logits"], atol=manifest["validation"]["atol"], rtol=manifest["validation"]["rtol"]):
                    raise RuntimeError("output-complete inference numerical gate failed")
                del values
            if cuda:
                for _ in range(args.profile_repeats):
                    marks = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
                    for mark in marks:
                        mark.record()
                    marks[-1].synchronize()
                    values = forward(torch, tensors, marks)
                    marks[-1].synchronize()
                    for index, key in enumerate(STAGES):
                        timing["stages_device_ms"][key].append(marks[index].elapsed_time(marks[index + 1]))
                    timing["profiled_whole_device_ms"].append(marks[0].elapsed_time(marks[-1]))
                    if not audit(host_arrays(values), arrays, manifest)["passed"]:
                        raise RuntimeError("profiled inference numerical gate failed")
                    del values
            np.savez(output / "outputs.npz", **actual)
            result["outputs_sha256"] = sha256(output / "outputs.npz")
        result["status"] = "complete"
        result["performance_gate"] = dict(numerical=True, same_input_repeats=True,
            cross_device_comparison="requires matching bundle digests and explicitly matched completion windows; no speedup inferred here")
        save()
        print(str(output / "result.json"))
        return 0
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        save()
        raise


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph", choices=("cora", "arxiv"), default="cora")
    p.add_argument("--bundle", required=True)
    p.add_argument("--output", required=True, help="new directory")
    p.add_argument("--expected-manifest", help="submission-time manifest SHA256")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--require-device", default="H100", help="GPU model substring, defaults H100")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--profile-repeats", type=int, default=5)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if not 0 <= args.warmup <= 10000 or not 1 <= args.repeats <= 1000 or not 1 <= args.profile_repeats <= 1000:
        p.error("require 0<=warmup<=10000 and 1<=repeats,profile-repeats<=1000")
    if args.graph == "arxiv":
        from .arxiv import run_arxiv
        return run_arxiv(args)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
