import contextlib
import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from gcn_baseline.resident_throughput import device_window_rates, measure_window, report, request_ids
from pegasus import submit
from test_baseline import fixture


class ResidentThroughputTests(unittest.TestCase):
    def test_slowest_gpu_can_change_between_windows(self):
        rates = device_window_rates([[12, 3], [2, 8]], 10)
        self.assertEqual(rates["longest_cuda_ms_by_window"], [12, 8])
        self.assertEqual(rates["device_span_rate_upper_bound"], 40 * 1000 / (12 + 8))
        self.assertEqual(rates["device_requests_per_second_by_rank"], [20 * 1000 / 15, 2000.0])

    def test_rank_and_window_keys_cover_each_request_once(self):
        ids = [key for window in range(3) for rank in range(8) for key in request_ids(rank, 8, window, 6)]
        self.assertEqual(ids, list(range(3 * 8 * 6)))

    def test_elapsed_time_stops_before_releasing_workers_to_read_back(self):
        actions = []
        dist = Mock()
        dist.barrier.side_effect = lambda: actions.append("barrier")
        dist.broadcast.side_effect = lambda signal, src: actions.append("release")
        batch = Mock()
        batch.dispatch.side_effect = lambda: actions.append("enqueue")

        def complete():
            actions.append("done on device")
            return 7.0

        def clock():
            actions.append("clock")
            return 10 * len(actions)

        batch.synchronize.side_effect = complete
        with patch("gcn_baseline.resident_throughput.perf_counter_ns", clock):
            elapsed, ms = measure_window(dist, None, batch)
        self.assertEqual(actions, ["barrier", "clock", "release", "enqueue", "done on device",
                                   "barrier", "clock", "barrier"])
        self.assertEqual((elapsed, ms), (50, 7.0))

    def test_submitter_and_report_use_distinct_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            fixture(tmp / "cora")
            campaign = tmp / "campaign"
            argv = ["--resident-throughput", "--batch-size", "3", "--queued-batches", "2",
                    "--windows", "4", "--output", str(campaign), "--account", "AC2"]
            with patch.object(submit, "DATA", tmp), patch.object(submit, "FIXTURES", tmp), \
                 patch.object(submit.shutil, "which", return_value="/mock/uv"), \
                 patch.object(submit.subprocess, "run", return_value=submit.subprocess.CompletedProcess([], 0, "ok", "")), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(argv), 0)
            receipt = json.loads((campaign / "submission.json").read_text())
            plan = receipt["resident_throughput"]
            self.assertEqual(plan["nodes"], [1, 2, 4, 8])
            self.assertNotIn("throughput", receipt)
            for job in receipt["jobs"]:
                cmd = job["command"]
                variables = cmd[cmd.index("-v") + 1].split(",")
                self.assertIn("GCN_RESIDENT_THROUGHPUT=1", variables)
                self.assertIn("GCN_BATCH_SIZE=3", variables)
                self.assertIn("GCN_QUEUED_BATCHES=2", variables)
                self.assertIn("GCN_WINDOWS=4", variables)
                self.assertFalse(any(v.startswith("GCN_P95_US=") for v in variables))
            self.assertIn("gcn_baseline/resident_throughput.py", receipt["source_files"])
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(report(campaign), 1)
            self.assertEqual(printed.getvalue().count("no result"), 4)
            for nodes in plan["nodes"]:
                output = campaign / f"nodes-{nodes:02d}"
                output.mkdir()
                count = nodes * 3 * 2 * 4
                result = dict(plan, nodes=nodes, schema="cora-resident-throughput-v1", status="complete",
                              bundle_manifest_sha256=receipt["bundle_manifest_sha256"], completed=count,
                              validated_requests=count, **device_window_rates([[300] * 4] * nodes, 6),
                              cohort_elapsed_ns_by_window=[400_000_000] * 4,
                              cohort_requests_per_second=15.0 * nodes)
                for rank in range(nodes):
                    windows = []
                    for i in range(4):
                        payload = f"rank-{rank:02d}-window-{i:04d}.npz"
                        data = payload.encode()
                        (output / payload).write_bytes(data)
                        windows.append(dict(window=i, completed=6, output_file=payload,
                                            first_request_id=request_ids(rank, nodes, i, 6).start,
                                            output_sha256=hashlib.sha256(data).hexdigest(), cuda_ms=300,
                                            validation=dict(passed=True, requests=6, vertex_rows=6 * 2708,
                                                            logits=6 * 2708 * 7, argmax_mismatches=0)))
                    (output / f"rank-{rank:02d}.json").write_text(json.dumps(
                        dict(rank=rank, windows=windows, completed=24)))
                (output / "result.json").write_text(json.dumps(result))
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(report(campaign), 0)
            self.assertEqual(printed.getvalue().count("\tcomplete\n"), 4)
            changed = output / "rank-07-window-0003.npz"
            original = changed.read_bytes()
            changed.write_bytes(b"truncated")
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "changed output"):
                report(campaign)
            changed.unlink()
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "missing"):
                report(campaign)
            changed.write_bytes(original)
            record = output / "rank-07.json"
            saved = record.read_bytes()
            record.unlink()
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "worker record"):
                report(campaign)
            record.write_bytes(saved)
            result["validated_requests"] -= 1
            (output / "result.json").write_text(json.dumps(result))
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                report(campaign)

    def test_latency_limit_is_exclusive_to_closed_loop_mode(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            submit.main(["--resident-throughput", "--p95-limit-us", "200", "--account", "AC2",
                         "--output", "unused", "--dry-run"])


if __name__ == "__main__":
    unittest.main()
