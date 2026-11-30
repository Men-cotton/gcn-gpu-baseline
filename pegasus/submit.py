"""Manually submit independent fixed-input H100 repetitions to Pegasus qsub."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "data" / "cora"
FROZEN_MANIFEST = ROOT / "fixtures" / "cora" / "manifest.json"


def env_value(value):
    value = str(value)
    if any(c in value for c in ",\r\n\0"):
        raise ValueError("qsub -v values cannot contain commas, newlines or NUL")
    return value


def command(args, source, output, index, manifest_hash, uv):
    variables = dict(GCN_ROOT=source, GCN_UV=uv, GCN_VENV=ROOT / ".venv",
        GCN_BUNDLE=BUNDLE, GCN_OUTPUT=output / f"run-{index:02d}",
        GCN_EXPECTED_MANIFEST=manifest_hash, GCN_CUDA_MODULE=args.cuda_module,
        GCN_WARMUP=args.warmup, GCN_REPEATS=args.repeats, GCN_PROFILE_REPEATS=args.profile_repeats)
    return ["qsub", "-A", args.account, "-q", args.queue, "-b", "1", "-l",
            "elapstim_req=" + args.walltime, "-o", str(output / f"job-{index:02d}.out"),
            "-e", str(output / f"job-{index:02d}.err"), "-v",
            ",".join(k + "=" + env_value(v) for k, v in variables.items()), str(source / "pegasus/run.pbs")]


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, help="fresh shared filesystem result directory")
    p.add_argument("--account", required=True, help="Pegasus qsub -A allocation, e.g. AC2")
    p.add_argument("--queue", default="gpu")
    p.add_argument("--walltime", default="00:15:00")
    p.add_argument("--cuda-module", default="cuda", help="module name; none for preconfigured environments")
    p.add_argument("--jobs", type=int, default=3, help="independent process/jobs; default 3")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeats", type=int, default=30)
    p.add_argument("--profile-repeats", type=int, default=5)
    p.add_argument("--dry-run", action="store_true", help="print exact argv without writes or qsub")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if not 1 <= args.jobs <= 16 or not 0 <= args.warmup <= 10000 or not 1 <= args.repeats <= 1000 or not 1 <= args.profile_repeats <= 1000:
            raise ValueError("invalid job/repetition count")
        if not re.fullmatch(r"\d{2}:[0-5]\d:[0-5]\d", args.walltime) or args.walltime == "00:00:00":
            raise ValueError("walltime must be positive HH:MM:SS")
        for value in (args.account, args.queue):
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
                raise ValueError("invalid account or queue")
        manifest_path = BUNDLE / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError("Cora inputs missing. Run 'uv run --locked prepare_cora.py' in the checkout first.")
        manifest_bytes = manifest_path.read_bytes()
        if manifest_bytes != FROZEN_MANIFEST.read_bytes():
            raise ValueError("prepared manifest differs from the frozen Cora manifest")
        manifest = json.loads(manifest_bytes)
        if manifest.get("schema") != "matched-gcn-bundle-v1":
            raise ValueError("unsupported bundle schema")
        if (BUNDLE / "tensors.npz").stat().st_size > 128 << 20:
            raise ValueError("tensor bundle exceeds bound")
        tensor_hash = hashlib.sha256((BUNDLE / "tensors.npz").read_bytes()).hexdigest()
        if tensor_hash != manifest["files"]["tensors.npz"]:
            raise ValueError("tensor archive digest mismatch")
        manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
        uv = shutil.which("uv")
        if uv is None:
            raise ValueError("uv executable not found on PATH")
        output = Path(args.output).resolve()
        if output.exists():
            raise ValueError("output already exists; choose a fresh directory")
        source = output / "source"
        commands = [command(args, source, output, i, manifest_hash, Path(uv).absolute()) for i in range(args.jobs)]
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
            source_hashes[str(file.relative_to(ROOT))] = hashlib.sha256(target.read_bytes()).hexdigest()
        record = dict(schema="matched-gcn-submission-v1", bundle_manifest_sha256=manifest_hash,
                      bundle_tensors_sha256=tensor_hash, source_files=source_hashes, jobs=[])
        receipt = output / "submission.json"
        def save():
            receipt.write_text(json.dumps(record, indent=2) + "\n")
        save()
        for index, cmd in enumerate(commands):
            item = dict(index=index, command=cmd, state="dispatching")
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
