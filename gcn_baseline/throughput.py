"""Replicated, closed-loop full-Cora inference on one H100 per Pegasus node."""
import argparse
import json
import math
import os
from pathlib import Path
import socket
from time import perf_counter_ns

import numpy as np

from .contract import audit, load_bundle, sha256
from .run import configure_precision, forward, host_arrays, prepare_cpu


def write_json(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def measure(dist, signal, requests, infer, synchronize):
    """Only rank zero's interval is used as the cohort denominator."""
    latencies = np.empty(requests, dtype=np.int64)
    dist.barrier()  # all workers have finished warming up
    start = perf_counter_ns()
    dist.broadcast(signal, src=0)
    for i in range(requests):
        begin = perf_counter_ns()
        values = infer()
        synchronize()
        latencies[i] = perf_counter_ns() - begin
        if i + 1 < requests:
            del values
    dist.barrier()  # all last requests have completed
    elapsed = perf_counter_ns() - start
    return elapsed, latencies, values


def summarize(samples, elapsed_ns, limit_us):
    pooled = np.concatenate(samples)
    p50, p95 = np.percentile(pooled, [50, 95]) / 1000
    worker_p95 = [float(np.percentile(series, 95) / 1000) for series in samples]
    passed = bool(p95 <= limit_us and max(worker_p95) <= limit_us)
    completed = int(pooled.size)
    on_time = int(np.count_nonzero(pooled <= limit_us * 1000))
    rate = completed * 1e9 / elapsed_ns
    return dict(completed=completed, elapsed_ns=elapsed_ns, requests_per_second=rate,
                p50_us=float(p50), p95_us=float(p95), worker_p95_us=worker_p95,
                within_limit=on_time, within_limit_per_second=on_time * 1e9 / elapsed_ns,
                slo_met=passed, qualified_requests_per_second=rate if passed else None)


def worker(args, rank, dist, torch):
    hosts = [None] * args.nodes
    dist.all_gather_object(hosts, socket.gethostname())
    if len(set(hosts)) != args.nodes:
        raise ValueError(f"expected one worker per distinct host, got {hosts}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    precision = configure_precision(torch)
    torch.cuda.set_device(0)
    device = torch.cuda.get_device_name(0)
    if args.require_device not in device:
        raise ValueError(f"required {args.require_device}, found {device}")
    if sha256(args.bundle / "manifest.json") != args.expected_manifest:
        raise ValueError("bundle manifest changed since submission")
    manifest, arrays = load_bundle(args.bundle)
    if not manifest["validation"]["full_graph"]:
        raise ValueError("throughput requires full Cora")
    tensors = {k: t.cuda() for k, t in prepare_cpu(torch, arrays).items()}
    def infer():
        return forward(torch, tensors)
    def validate(values):
        check = audit(host_arrays(values), arrays, manifest)
        if not check["passed"]:
            raise ValueError(f"rank {rank} numerical gate failed: {check}")
        return check
    end = torch.cuda.Event()
    def synchronize():
        end.record()
        end.synchronize()

    with torch.inference_mode():
        first = validate(infer())
        for _ in range(args.warmup):
            infer()
            synchronize()
        synchronize()
        elapsed, samples, last = measure(dist, torch.zeros(1), args.requests, infer, synchronize)
        final = validate(last)

    prefix = args.output / f"rank-{rank:02d}"
    np.save(prefix.with_suffix(".npy"), samples, allow_pickle=False)
    write_json(prefix.with_suffix(".json"), dict(rank=rank, host=hosts[rank], device=device,
               torch=str(torch.__version__), cuda=torch.version.cuda, precision=precision,
               first_validation=first, last_validation=final))
    dist.barrier()  # raw samples and numerical checks are now on shared storage
    if rank == 0:
        series = [np.load(args.output / f"rank-{i:02d}.npy", allow_pickle=False)
                  for i in range(args.nodes)]
        if any(s.shape != (args.requests,) or np.any(s <= 0) for s in series):
            raise ValueError("incomplete latency samples")
        write_json(args.output / "result.json", dict(schema="cora-throughput-v1", status="complete",
                   nodes=args.nodes, hosts=hosts, bundle_manifest_sha256=args.expected_manifest,
                   requests_per_node=args.requests, warmup=args.warmup, p95_limit_us=args.p95_limit_us,
                   **summarize(series, elapsed, args.p95_limit_us)))


def run(args):
    import torch
    import torch.distributed as dist
    rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
    try:
        if int(os.environ["OMPI_COMM_WORLD_SIZE"]) != args.nodes or int(os.environ["OMPI_COMM_WORLD_LOCAL_SIZE"]) != 1:
            raise ValueError("Open MPI placement differs from allocation")
        if args.requests < 1 or args.warmup < 0 or not math.isfinite(args.p95_limit_us) or args.p95_limit_us <= 0:
            raise ValueError("invalid workload or p95 limit")
        store = (args.output.resolve() / "rendezvous").as_uri()
        dist.init_process_group("gloo", init_method=store, rank=rank, world_size=args.nodes)
        worker(args, rank, dist, torch)
    except Exception as exc:
        write_json(args.output / f"rank-{rank:02d}-error.json", dict(rank=rank, error=str(exc)))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def report(campaign):
    receipt = json.loads((campaign / "submission.json").read_text())
    plan = receipt["throughput"]
    jobs = {job["nodes"]: job for job in receipt["jobs"]}
    print("nodes\tcompleted\treq/s\tp50_us\tp95_us\tworst_rank_p95_us\tp95_limit_us\tqualified_req/s\tstate")
    complete = True
    for nodes in plan["nodes"]:
        directory = campaign / f"nodes-{nodes:02d}"
        result = directory / "result.json"
        if not result.exists():
            state = jobs.get(nodes, {}).get("state", "undispatched")
            state = "failed" if any(directory.glob("rank-*-error.json")) else state
            print(f"{nodes}\t-\t-\t-\t-\t-\t{plan['p95_limit_us']:g}\t-\t{state} (no result)")
            complete = False
            continue
        r = json.loads(result.read_text())
        if (r["schema"] != "cora-throughput-v1" or r["status"] != "complete" or r["nodes"] != nodes
                or r["bundle_manifest_sha256"] != receipt["bundle_manifest_sha256"]
                or any(r[k] != plan[k] for k in ("requests_per_node", "warmup", "p95_limit_us"))
                or r["completed"] != nodes * plan["requests_per_node"]):
            raise ValueError(f"inconsistent result in {directory}")
        rate = r["requests_per_second"]
        qualified = f"{rate:.1f}" if r["slo_met"] else "-"
        state = "met" if r["slo_met"] else "missed"
        print(f"{nodes}\t{r['completed']}\t{rate:.1f}\t{r['p50_us']:.2f}\t{r['p95_us']:.2f}\t"
              f"{max(r['worker_p95_us']):.2f}\t{r['p95_limit_us']:g}\t{qualified}\t{state}")
    return 0 if complete else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("report").add_argument("campaign", type=Path)
    worker_args = sub.add_parser("run")
    worker_args.add_argument("--output", required=True, type=Path)
    worker_args.add_argument("--bundle", required=True, type=Path)
    worker_args.add_argument("--expected-manifest", required=True)
    worker_args.add_argument("--nodes", required=True, type=int)
    worker_args.add_argument("--requests", required=True, type=int)
    worker_args.add_argument("--warmup", required=True, type=int)
    worker_args.add_argument("--p95-limit-us", required=True, type=float)
    worker_args.add_argument("--require-device", default="H100")
    args = p.parse_args()
    if args.action == "report":
        return report(args.campaign)
    run(args)


if __name__ == "__main__":
    raise SystemExit(main())
