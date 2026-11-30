"""Batched resident Cora inference with retained outputs on one H100 per rank."""
import argparse
import json
import math
import os
from pathlib import Path
import socket
from time import perf_counter_ns

import numpy as np

from .bundles import file_hash
from .contract import load_bundle
from .run import configure_precision
from .throughput import write_json


def request_ids(rank, nodes, window, count):
    first = (window * nodes + rank) * count
    return range(first, first + count)


def measure_window(dist, signal, batch):
    """Rank zero times the release through the last worker's GPU completion."""
    dist.barrier()
    start = perf_counter_ns()
    dist.broadcast(signal, src=0)
    batch.dispatch()
    device_ms = batch.synchronize()
    dist.barrier()
    elapsed_ns = perf_counter_ns() - start
    # Keep all readbacks on the far side of rank zero's stop timestamp.
    dist.barrier()
    if device_ms is None or not math.isfinite(device_ms) or device_ms <= 0:
        raise ValueError(f"invalid CUDA event interval {device_ms}")
    return elapsed_ns, device_ms


def device_window_rates(intervals_ms, requests_per_rank_window):
    """Bound the common device span without comparing absolute GPU timestamps."""
    intervals = np.asarray(intervals_ms, dtype=np.float64)
    if (intervals.ndim != 2 or not intervals.size or requests_per_rank_window < 1
            or not np.isfinite(intervals).all() or np.any(intervals <= 0)):
        raise ValueError("expected positive CUDA durations for every rank and window")
    ranks, windows = intervals.shape
    completed_per_rank = requests_per_rank_window * windows
    longest = intervals.max(axis=0)
    return dict(
        cuda_ms_by_rank_window=intervals.tolist(),
        longest_cuda_ms_by_window=longest.tolist(),
        device_requests_per_second_by_rank=(1000 * completed_per_rank / intervals.sum(axis=1)).tolist(),
        device_span_rate_upper_bound=1000 * completed_per_rank * ranks / float(longest.sum()),
    )


def worker(args, rank, torch, dist):
    from .resident_batch import prepare_window

    hosts = [None] * args.nodes
    dist.all_gather_object(hosts, socket.gethostname())
    if len(set(hosts)) != args.nodes:
        raise ValueError(f"expected one worker per host, got {hosts}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    precision = configure_precision(torch)
    torch.cuda.set_device(0)
    device = torch.cuda.get_device_name(0)
    if args.require_device not in device:
        raise ValueError(f"required {args.require_device}, found {device}")
    if file_hash(args.bundle / "manifest.json") != args.expected_manifest:
        raise ValueError("bundle manifest changed since submission")
    manifest, arrays = load_bundle(args.bundle)
    if not manifest["validation"]["full_graph"]:
        raise ValueError("resident benchmark requires the complete Cora graph")

    count = args.batch_size * args.queued_batches
    windows = []
    cohort_ns = []
    signal = torch.zeros(1)
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        for i in range(args.windows):
            ids = request_ids(rank, args.nodes, i, count)
            batch = prepare_window(torch, arrays, manifest, torch.device("cuda:0"), ids, args.batch_size)
            batch.warmup(args.warmup)
            torch.cuda.synchronize()
            elapsed_ns, device_ms = measure_window(dist, signal, batch)
            keys, logits, check = batch.collect()
            if (not check["passed"] or check["requests"] != count
                    or keys.shape != (count, len(arrays["x"]))
                    or logits.shape != (*keys.shape, arrays["w1"].shape[1])):
                raise ValueError("incomplete retained output window")
            filename = f"rank-{rank:02d}-window-{i:04d}.npz"
            path = args.output / filename
            np.savez(path, packed_keys=keys, logits=logits)
            windows.append(dict(window=i, first_request_id=ids.start, completed=count, cuda_ms=device_ms,
                                output_file=filename, output_sha256=file_hash(path), validation=check))
            cohort_ns.append(elapsed_ns)
            del keys, logits, batch
    local_ms = sum(w["cuda_ms"] for w in windows)
    completed = count * args.windows
    rank_record = dict(rank=rank, host=hosts[rank], device=device, torch=str(torch.__version__),
                       cuda=torch.version.cuda, precision=precision, windows=windows, completed=completed,
                       cuda_ms=local_ms, device_requests_per_second=completed * 1000 / local_ms)
    write_json(args.output / f"rank-{rank:02d}.json", rank_record)
    # All ranks have retrieved, audited and written every timed result.
    window_intervals = [None] * args.nodes
    dist.all_gather_object(window_intervals, [w["cuda_ms"] for w in windows])
    if rank == 0:
        total = completed * args.nodes
        write_json(args.output / "result.json", dict(
            schema="cora-resident-throughput-v1", status="complete", nodes=args.nodes, hosts=hosts,
            bundle_manifest_sha256=args.expected_manifest, batch_size=args.batch_size,
            queued_batches=args.queued_batches, windows=args.windows, warmup=args.warmup,
            completed=total, validated_requests=total, cohort_elapsed_ns_by_window=cohort_ns,
            cohort_requests_per_second=total * 1e9 / sum(cohort_ns),
            **device_window_rates(window_intervals, count),
            outputs="rank-*-window-*.npz contain packed request/vertex keys and all FP32 logits",
            cohort_boundary="Sum of rank-zero host windows from release through all workers' final CUDA "
                            "events and finish barrier. Input setup, output readback, audit and writes are outside.",
            device_boundary="Per-GPU CUDA event windows include queued batched forward passes and stores "
                            "to distinct device result slots. Rates use each GPU's own event clock.",
            device_span_bound="The longest measured GPU duration in each window lower-bounds its span "
                              "from the first GPU start to last GPU stop. The total graph count divided "
                              "by the sum of these maxima bounds this run's device-span rate from above.",
        ))


def run(args):
    import torch
    import torch.distributed as dist

    rank = int(os.environ["OMPI_COMM_WORLD_RANK"])
    try:
        if int(os.environ["OMPI_COMM_WORLD_SIZE"]) != args.nodes or int(os.environ["OMPI_COMM_WORLD_LOCAL_SIZE"]) != 1:
            raise ValueError("Open MPI placement differs from allocation")
        if min(args.batch_size, args.queued_batches, args.windows, args.nodes) < 1 or args.warmup < 0:
            raise ValueError("invalid resident workload size")
        if args.nodes * args.windows * args.queued_batches * args.batch_size > 2**32:
            raise ValueError("workload exceeds the uint32 request ID range")
        store = (args.output.resolve() / "rendezvous").as_uri()
        dist.init_process_group("gloo", init_method=store, rank=rank, world_size=args.nodes)
        worker(args, rank, torch, dist)
    except Exception as exc:
        write_json(args.output / f"rank-{rank:02d}-error.json", dict(rank=rank, error=str(exc)))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def verify_recorded_outputs(directory, result):
    nodes, windows = result["nodes"], result["windows"]
    count = result["batch_size"] * result["queued_batches"]
    for rank in range(nodes):
        record_path = directory / f"rank-{rank:02d}.json"
        if not record_path.is_file():
            raise ValueError(f"missing worker record: {record_path}")
        worker = json.loads(record_path.read_text())
        if (worker["rank"] != rank or worker["completed"] != windows * count
                or len(worker["windows"]) != windows):
            raise ValueError(f"inconsistent worker record: {record_path}")
        for i, w in enumerate(worker["windows"]):
            filename = f"rank-{rank:02d}-window-{i:04d}.npz"
            check = w["validation"]
            if (w["window"] != i or w["first_request_id"] != request_ids(rank, nodes, i, count).start
                    or w["completed"] != count or w["output_file"] != filename
                    or w["cuda_ms"] != result["cuda_ms_by_rank_window"][rank][i]
                    or check["passed"] is not True or check["requests"] != count
                    or check["vertex_rows"] != count * 2708 or check["logits"] != count * 2708 * 7
                    or check["argmax_mismatches"] != 0):
                raise ValueError(f"invalid returned window {i} in {record_path}")
            path = directory / filename
            if not path.is_file() or file_hash(path) != w["output_sha256"]:
                raise ValueError(f"missing or changed output: {path}")


def report(campaign):
    receipt = json.loads((campaign / "submission.json").read_text())
    plan = receipt["resident_throughput"]
    jobs = {job["nodes"]: job["state"] for job in receipt["jobs"]}
    print("nodes\tvalidated_graphs\tcohort_req/s\tdevice_span_upper_bound_req/s\tdevice_req/s_by_rank\tstate")
    complete = True
    for nodes in plan["nodes"]:
        directory = campaign / f"nodes-{nodes:02d}"
        result = directory / "result.json"
        if not result.exists():
            state = "failed" if any(directory.glob("rank-*-error.json")) else jobs.get(nodes, "undispatched")
            print(f"{nodes}\t-\t-\t-\t-\t{state} (no result)")
            complete = False
            continue
        r = json.loads(result.read_text())
        expected = nodes * plan["batch_size"] * plan["queued_batches"] * plan["windows"]
        if (r["schema"] != "cora-resident-throughput-v1" or r["status"] != "complete" or r["nodes"] != nodes
                or r["bundle_manifest_sha256"] != receipt["bundle_manifest_sha256"]
                or any(r[k] != plan[k] for k in ("batch_size", "queued_batches", "windows", "warmup"))
                or r["completed"] != expected or r["validated_requests"] != expected
                or len(r["device_requests_per_second_by_rank"]) != nodes):
            raise ValueError(f"inconsistent result in {directory}")
        timings = np.asarray(r["cuda_ms_by_rank_window"], dtype=np.float64)
        if timings.shape != (nodes, plan["windows"]):
            raise ValueError(f"incomplete rank-by-window CUDA intervals in {directory}")
        derived = device_window_rates(timings, plan["batch_size"] * plan["queued_batches"])
        if any(r[key] != value for key, value in derived.items()):
            raise ValueError(f"CUDA rates disagree with the stored intervals in {directory}")
        host_ns = np.asarray(r["cohort_elapsed_ns_by_window"], dtype=np.float64)
        if (host_ns.shape != (plan["windows"],) or not np.isfinite(host_ns).all()
                or np.any(host_ns < 1e6 * np.asarray(r["longest_cuda_ms_by_window"]))
                or not math.isclose(r["cohort_requests_per_second"], expected * 1e9 / host_ns.sum())):
            raise ValueError(f"host envelope does not bracket the recorded CUDA windows in {directory}")
        verify_recorded_outputs(directory, r)
        rates = ",".join(f"{v:.1f}" for v in r["device_requests_per_second_by_rank"])
        print(f"{nodes}\t{expected}\t{r['cohort_requests_per_second']:.1f}\t"
              f"{r['device_span_rate_upper_bound']:.1f}\t{rates}\tcomplete")
    return 0 if complete else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("report").add_argument("campaign", type=Path)
    w = sub.add_parser("run")
    w.add_argument("--output", required=True, type=Path)
    w.add_argument("--bundle", required=True, type=Path)
    w.add_argument("--expected-manifest", required=True)
    w.add_argument("--nodes", required=True, type=int)
    w.add_argument("--warmup", required=True, type=int)
    w.add_argument("--batch-size", required=True, type=int)
    w.add_argument("--queued-batches", required=True, type=int)
    w.add_argument("--windows", required=True, type=int)
    w.add_argument("--require-device", default="H100")
    args = p.parse_args()
    if args.action == "report":
        return report(args.campaign)
    run(args)


if __name__ == "__main__":
    raise SystemExit(main())
