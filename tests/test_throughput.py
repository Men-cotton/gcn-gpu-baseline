import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from gcn_baseline.throughput import report, summarize
from pegasus import submit
from test_baseline import fixture


class ThroughputTests(unittest.TestCase):
    def test_batch_launcher_ignores_shadow_mpirun_and_checks_version(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shadow = root / "conda-bin"
            ompi = root / "openmpi-bin"
            shadow.mkdir()
            ompi.mkdir()
            for path, script in (
                (shadow / "mpirun", 'exit 99'),
                (ompi / "ompi_info", 'exit 0'),
                (ompi / "mpirun", 'if [[ $1 == --version ]]; then echo "$BANNER"; else printf "%s\\n" "$@"; fi'),
            ):
                path.write_text("#!/bin/bash\n" + script + "\n")
                path.chmod(0o755)
            modules = root / "modules.sh"
            modules.write_text("""module() {
    echo "$*" >> "$MODULE_LOG"
    case "$*" in
        "unload cuda/11.8") LOADEDMODULES=intelpython/2022.3.1 ;;
        "load openmpi/5.0.10/gcc11.4.0-cuda12.6.3") [[ $LOADEDMODULES != *cuda/11.8* ]] ;;
        *) return 1 ;;
    esac
}
""")
            env = dict(os.environ, PATH=f"{shadow}:{ompi}:{os.environ['PATH']}", GCN_NODES="2",
                       GCN_MPI_PROBE="1", NQSV_MPI_VER="5.0.10/gcc11.4.0-cuda12.6.3",
                       BASH_ENV=str(modules), MODULE_LOG=str(root / "module.log"),
                       NQSV_MPIOPTS="--leave-session-attached -hostfile /nodes",
                       BANNER="mpirun (Open MPI) 5.0.10")
            script = ["bash", str(submit.ROOT / "pegasus/run.pbs")]
            env.pop("GCN_CUDA_MODULE", None)
            for inherited in ("", "intelpython/2022.3.1:cuda/11.8", "cuda/12.6.3"):
                Path(env["MODULE_LOG"]).write_text("")
                env["LOADEDMODULES"] = inherited
                ok = subprocess.run(script, env=env, check=True, capture_output=True, text=True)
                expected = ["unload cuda/11.8"] if "cuda/11.8" in inherited else []
                self.assertEqual(Path(env["MODULE_LOG"]).read_text().splitlines(),
                                 expected + ["load openmpi/" + env["NQSV_MPI_VER"]])
            self.assertIn(str(ompi / "mpirun"), ok.stderr)
            self.assertEqual(ok.stdout.splitlines()[:7],
                             ["--leave-session-attached", "-hostfile", "/nodes", "-np", "2", "-npernode", "1"])
            self.assertEqual(ok.stdout.splitlines()[-1], "hostname")
            env["BANNER"] = "mpirun (Open MPI) 4.1.6"
            bad = subprocess.run(script, env=env, capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(bad.stdout, "")

    def test_slow_rank_disqualifies_rate_even_when_pooled_p95_meets_limit(self):
        fast = np.full(100, 1000)
        tail = fast.copy()
        tail[-8:] = 5000
        result = summarize([fast, tail], 2_000_000_000, 1)
        self.assertEqual(result["p95_us"], 1)
        self.assertEqual(result["requests_per_second"], 100)
        self.assertEqual(result["within_limit_per_second"], 96)
        self.assertIsNone(result["qualified_requests_per_second"])
        self.assertEqual(summarize([fast, tail], 2_000_000_000, 5)["qualified_requests_per_second"], 100)

    def test_campaign_receipt_results_and_incomplete_report(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            fixture(tmp / "cora")
            campaign = tmp / "campaign"
            argv = ["--throughput", "--output", str(campaign), "--account", "AC2",
                    "--p95-limit-us", "200", "--requests-per-node", "10"]
            with patch.object(submit, "DATA", tmp), patch.object(submit, "FIXTURES", tmp), \
                 patch.object(submit.shutil, "which", return_value="/mock/uv"), \
                 patch.object(submit.subprocess, "run", return_value=submit.subprocess.CompletedProcess([], 0, "ok", "")), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(argv), 0)
            receipt = json.loads((campaign / "submission.json").read_text())
            self.assertIn("gcn_baseline/throughput.py", receipt["source_files"])
            self.assertEqual([j["nodes"] for j in receipt["jobs"]], [1, 2, 4, 8])
            for job in receipt["jobs"]:
                cmd = job["command"]
                self.assertEqual(cmd[cmd.index("-q") + 1], "gpu")
                self.assertEqual(cmd[cmd.index("-b") + 1], str(job["nodes"]))
                self.assertEqual(cmd[cmd.index("-T") + 1], "openmpi")
                variables = cmd[cmd.index("-v") + 1].split(",")
                self.assertFalse(any(v.startswith("GCN_CUDA_MODULE=") for v in variables))
                self.assertIn("GCN_P95_US=200.0", variables)
                self.assertIn("GCN_REQUESTS=10", variables)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(report(campaign), 1)
            self.assertEqual(out.getvalue().count("no result"), 4)
            for n in (1, 2, 4, 8):
                d = campaign / f"nodes-{n:02d}"
                d.mkdir()
                record = dict(receipt["throughput"], nodes=n, schema="cora-throughput-v1", status="complete",
                              bundle_manifest_sha256=receipt["bundle_manifest_sha256"],
                              **summarize([np.full(10, n * 50000)] * n, 1_000_000_000, 200))
                (d / "result.json").write_text(json.dumps(record))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(report(campaign), 0)
            self.assertEqual(out.getvalue().count("\tmet\n"), 3)
            self.assertIn("\t-\tmissed", out.getvalue())
