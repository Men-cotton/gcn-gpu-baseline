import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from gcn_baseline.throughput import report, summarize
from pegasus import submit
from test_baseline import fixture


class ThroughputTests(unittest.TestCase):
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
