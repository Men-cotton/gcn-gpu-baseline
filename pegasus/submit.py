"""Manually submit independent fixed-input H100 repetitions to Pegasus qsub."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from gcn_baseline.bundles import file_hash, verify_bundle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIXTURES = ROOT / "fixtures"


def env_value(value):
    value = str(value)
    if any(c in value for c in ",\r\n\0"):
        raise ValueError("qsub -v values cannot contain commas, newlines or NUL")
    return value


def command(args, source, output, index, nodes, manifest_hash, uv):
    multi = args.throughput or args.resident_throughput
    name = f"nodes-{nodes:02d}" if multi else f"run-{index:02d}"
    log = name if multi else f"job-{index:02d}"
    variables = dict(GCN_ROOT=source, GCN_UV=uv, GCN_VENV=ROOT / ".venv",
        GCN_GRAPH=args.graph, GCN_BUNDLE=DATA / args.graph, GCN_OUTPUT=output / name,
        GCN_EXPECTED_MANIFEST=manifest_hash,
        GCN_WARMUP=args.warmup)
    if args.cuda_module is not None or not multi:
        variables["GCN_CUDA_MODULE"] = args.cuda_module or "cuda"
    cmd = ["qsub", "-A", args.account, "-q", args.queue, "-b", str(nodes)]
    if multi:
        cmd.extend(["-T", "openmpi"])
        variables.update(NQSV_MPI_VER=args.mpi_version, GCN_NODES=nodes)
        if args.resident_throughput:
            variables.update(GCN_RESIDENT_THROUGHPUT=1, GCN_BATCH_SIZE=args.batch_size,
                             GCN_QUEUED_BATCHES=args.queued_batches, GCN_WINDOWS=args.windows)
        else:
            variables.update(GCN_REQUESTS=args.requests_per_node, GCN_P95_US=args.p95_limit_us)
    else:
        variables.update(GCN_REPEATS=args.repeats, GCN_PROFILE_REPEATS=args.profile_repeats)
    return cmd + ["-l", "elapstim_req=" + args.walltime, "-o", str(output / (log + ".out")),
                  "-e", str(output / (log + ".err")), "-v",
                  ",".join(k + "=" + env_value(v) for k, v in variables.items()),
                  str(source / "pegasus/run.pbs")]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph", choices=("cora", "arxiv"), default="cora")
    p.add_argument("--output", required=True, help="fresh shared filesystem result directory")
    p.add_argument("--account", required=True, help="Pegasus qsub -A allocation, e.g. AC2")
    p.add_argument("--queue", default="gpu", help="Pegasus qsub queue (default: gpu)")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--throughput", action="store_true", help="closed-loop Cora on 1, 2, 4 and 8 nodes")
    modes.add_argument("--resident-throughput", action="store_true",
                       help="batched, prequeued full-logit Cora on 1, 2, 4 and 8 nodes")
    p.add_argument("--batch-size", type=int, help="requests per resident batch (default 8)")
    p.add_argument("--queued-batches", type=int, help="batches submitted before waiting (default 4)")
    p.add_argument("--windows", type=int, help="audited resident measurement windows (default 3)")
    p.add_argument("--p95-limit-us", type=float, help="common resident latency target for throughput")
    p.add_argument("--requests-per-node", type=int, help="measured full graphs per GPU (default 10000)")
    p.add_argument("--mpi-version", help="Pegasus NQSV_MPI_VER for throughput jobs")
    p.add_argument("--walltime", default="00:15:00")
    p.add_argument("--cuda-module", help="CUDA module override (default: MPI dependency for throughput, cuda for latency); none skips explicit CUDA setup")
    p.add_argument("--jobs", type=int, help="independent single-node latency jobs (default 3)")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, help="single-node latency samples (default 30)")
    p.add_argument("--profile-repeats", type=int, help="single-node stage profiles (default 5)")
    p.add_argument("--dry-run", action="store_true", help="print exact argv without writes or qsub")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if not 0 <= args.warmup <= 10000:
            raise ValueError("invalid warmup count")
        if not args.resident_throughput and any(v is not None for v in (args.batch_size, args.queued_batches, args.windows)):
            raise ValueError("batch-size, queued-batches and windows require --resident-throughput")
        if args.throughput or args.resident_throughput:
            if args.graph != "cora" or any(v is not None for v in (args.jobs, args.repeats, args.profile_repeats)):
                raise ValueError("throughput modes require Cora and their own workload counts")
            if args.resident_throughput:
                if args.p95_limit_us is not None or args.requests_per_node is not None:
                    raise ValueError("--resident-throughput uses batch-size, queued-batches and windows")
                args.batch_size = 8 if args.batch_size is None else args.batch_size
                args.queued_batches = 4 if args.queued_batches is None else args.queued_batches
                args.windows = 3 if args.windows is None else args.windows
                if min(args.batch_size, args.queued_batches, args.windows) < 1:
                    raise ValueError("batch-size, queued-batches and windows must be positive")
                if 8 * args.batch_size * args.queued_batches * args.windows > 2**32:
                    raise ValueError("resident campaign exceeds the uint32 request ID range")
            else:
                if args.p95_limit_us is None or not math.isfinite(args.p95_limit_us) or args.p95_limit_us <= 0:
                    raise ValueError("--throughput requires a positive finite --p95-limit-us")
                if args.requests_per_node is None:
                    args.requests_per_node = 10000
                if not 1 <= args.requests_per_node <= 1000000:
                    raise ValueError("--requests-per-node must be between 1 and 1000000")
            args.mpi_version = args.mpi_version or "5.0.10/gcc11.4.0-cuda12.6.3"
            sizes = [1, 2, 4, 8]
        else:
            if any(v is not None for v in (args.p95_limit_us, args.requests_per_node, args.mpi_version)):
                raise ValueError("latency target, requests per node and MPI version require --throughput")
            args.jobs = 3 if args.jobs is None else args.jobs
            args.repeats = 30 if args.repeats is None else args.repeats
            args.profile_repeats = 5 if args.profile_repeats is None else args.profile_repeats
            if not 1 <= args.jobs <= 16 or not 1 <= args.repeats <= 1000 or not 1 <= args.profile_repeats <= 1000:
                raise ValueError("invalid job/repetition count")
            sizes = [1] * args.jobs
        if not re.fullmatch(r"\d{2}:[0-5]\d:[0-5]\d", args.walltime) or args.walltime == "00:00:00":
            raise ValueError("walltime must be positive HH:MM:SS")
        for value in (args.account, args.queue):
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
                raise ValueError("invalid account or queue")
        bundle = DATA / args.graph
        if not (bundle / "manifest.json").is_file():
            raise ValueError(f"missing inputs: run 'uv run --locked prepare_graph.py {args.graph}' first")
        manifest_hash = file_hash(FIXTURES / args.graph / "manifest.json")
        if args.graph == "cora" and (bundle / "tensors.npz").stat().st_size > 128 << 20:
            raise ValueError("tensor bundle exceeds bound")
        manifest = verify_bundle(bundle, manifest_hash)
        uv = shutil.which("uv")
        if uv is None:
            raise ValueError("uv executable not found on PATH")
        output = Path(args.output).resolve()
        if output.exists():
            raise ValueError("output already exists; choose a fresh directory")
        source = output / "source"
        commands = [command(args, source, output, i, nodes, manifest_hash, Path(uv).absolute())
                    for i, nodes in enumerate(sizes)]
        if args.dry_run:
            for cmd in commands:
                print(shlex.join(cmd))
            return 0
        if shutil.which("qsub") is None:
            raise ValueError("qsub unavailable; run on Pegasus or use --dry-run")
        output.mkdir(parents=True)
        # Small source snapshot: no dependency/data duplication or scheduler daemon.
        (source / "gcn_baseline").mkdir(parents=True)
        (source / "pegasus").mkdir()
        files = list((ROOT / "gcn_baseline").glob("*.py")) + [ROOT / "pegasus/run.pbs", ROOT / "pyproject.toml", ROOT / "uv.lock"]
        source_hashes = {}
        for file in files:
            target = source / file.relative_to(ROOT)
            shutil.copyfile(file, target)
            target.chmod(0o444)
            source_hashes[str(file.relative_to(ROOT))] = file_hash(target)
        record = dict(schema="matched-gcn-submission-v1", bundle_manifest_sha256=manifest_hash,
                      graph=args.graph, bundle_files=manifest["files"], source_files=source_hashes, jobs=[])
        if args.graph == "cora":
            record["bundle_tensors_sha256"] = manifest["files"]["tensors.npz"]
        if args.throughput:
            record["throughput"] = dict(nodes=sizes, warmup=args.warmup, p95_limit_us=args.p95_limit_us,
                                        requests_per_node=args.requests_per_node)
        if args.resident_throughput:
            record["resident_throughput"] = dict(nodes=sizes, warmup=args.warmup, batch_size=args.batch_size,
                                                 queued_batches=args.queued_batches, windows=args.windows)
        receipt = output / "submission.json"
        def save():
            receipt.write_text(json.dumps(record, indent=2) + "\n")
        save()
        for index, cmd in enumerate(commands):
            item = dict(index=index, command=cmd, state="dispatching")
            if args.throughput or args.resident_throughput:
                item["nodes"] = sizes[index]
            record["jobs"].append(item)
            save()
            # A qsub failure stops this manual invocation. Never retry an unknown dispatch.
            try:
                result = subprocess.run(cmd, cwd=source, text=True, capture_output=True, timeout=60)
            except (OSError, subprocess.SubprocessError) as exc:
                item.update(state="submission_unknown", error=str(exc))
                save()
                raise
            item.update(state="submitted" if result.returncode == 0 else "rejected",
                        returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
            save()
            print(result.stdout.strip() or result.stderr.strip())
            if result.returncode:
                return result.returncode
        return 0
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
