import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import prepare_graph
from gcn_baseline.contract import audit, errors, load_bundle, reference

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("submit", ROOT / "pegasus/submit.py")
submit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(submit)


def fixture(path):
    # Duplicate/signed/zero edges, empty destination row, skew and tail features.
    a = dict(x=np.array([[1, 0, 0, 0, 2], [0, 2, 0, 0, 0], [0, 0, 1, 0, 1], [0, 0, 0, 0, 0]], dtype=np.float32),
             w0=np.arange(15, dtype=np.float32).reshape(5, 3) / 16,
             w1=np.array([[1, -1], [0.5, 1], [-0.25, 0.5]], dtype=np.float32),
             src=np.array([0, 0, 1, 2, 1, 3, 2], dtype=np.int64),
             dst=np.array([0, 0, 0, 0, 1, 1, 3], dtype=np.int64),
             coeff=np.array([1, -0.25, 0.5, 0, 1, 0.5, 1], dtype=np.float32),
             train_indices=np.array([0], dtype=np.int64), validation_indices=np.array([1, 2, 3], dtype=np.int64))
    order = np.argsort(a["dst"], kind="stable")
    a["a_indptr"] = np.r_[0, np.cumsum(np.bincount(a["dst"], minlength=4))].astype(np.int64)
    a["a_indices"] = a["src"][order]
    a["a_values"] = a["coeff"][order]
    ref = reference(a)
    a.update({"ref_" + key: val for key, val in ref.items()})
    a["labels"] = np.argmax(ref["logits"], axis=1).astype(np.int64)
    path.mkdir()
    np.savez(path / "tensors.npz", **a)
    manifest = dict(schema="matched-gcn-bundle-v1", model={"formula": "A(ReLU(A(XW0))W1)", "precision": "float32", "nodes": 4, "features": 5, "hidden": 3, "classes": 2, "bias": False, "layers": 2},
                    files={"tensors.npz": hashlib.sha256((path / "tensors.npz").read_bytes()).hexdigest()},
                    tensors={k: dict(dtype=v.dtype.str, shape=list(v.shape), sha256=hashlib.sha256(v.tobytes()).hexdigest()) for k, v in a.items()},
                    validation=dict(atol=2e-5, rtol=2e-4, relative_floor=1e-12, full_graph=False, scope="synthetic"))
    (path / "manifest.json").write_text(json.dumps(manifest))
    return manifest, a


class ContractTests(unittest.TestCase):
    def test_original_occurrences_against_dense_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, a = fixture(Path(tmp) / "bundle")
            loaded, values = load_bundle(Path(tmp) / "bundle")
            dense = np.zeros((4, 4))
            np.add.at(dense, (a["dst"], a["src"]), a["coeff"])
            wanted = dense @ (np.maximum(dense @ (a["x"].astype(np.float64) @ a["w0"]), 0) @ a["w1"])
            np.testing.assert_allclose(values["ref_logits"], wanted, atol=1e-12, rtol=1e-12)
            report = audit(reference(a), a, manifest)
            self.assertTrue(report["passed"])
            self.assertIsNone(report["validation_accuracy"])

    def test_tolerance_relaxation_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle"
            manifest, _ = fixture(path)
            manifest["validation"]["atol"] = 100
            (path / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "tolerances"):
                load_bundle(path)

    def test_corrupted_bundle_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "bundle"
            fixture(directory)
            with (directory / "tensors.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                load_bundle(directory)

    def test_accuracy_alone_does_not_admit_changed_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, a = fixture(Path(tmp) / "bundle")
            actual = reference(a)
            actual["logits"] *= 2
            report = audit(actual, a, manifest)
            self.assertEqual(report["argmax_mismatches"], 0)
            self.assertFalse(report["passed"])
            self.assertGreater(report["tensors"]["logits"]["max_abs"], 0)

    def test_nonfinite_and_zero_denominator(self):
        self.assertAlmostEqual(errors(np.array([1e-13]), np.array([0.0]))["max_relative_floor"], 0.1)
        with self.assertRaises(ValueError):
            errors(np.array([np.nan]), np.array([0.0]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU PyTorch not installed")
    def test_cpu_pytorch_all_intermediates(self):
        import torch
        from gcn_baseline.run import configure_precision, forward, host_arrays, prepare_cpu
        torch.set_num_threads(1)
        configure_precision(torch)
        with tempfile.TemporaryDirectory() as tmp:
            manifest, a = fixture(Path(tmp) / "bundle")
            tensors = prepare_cpu(torch, a)
            self.assertEqual(tensors["a"]._nnz(), len(a["coeff"]) - 1)
            with torch.inference_mode():
                for _ in range(3):
                    self.assertTrue(audit(host_arrays(forward(torch, tensors)), a, manifest)["passed"])


class PreparationTests(unittest.TestCase):
    def test_bad_download_leaves_no_partial_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory) / "data" / "cora"
            with patch.object(prepare_graph, "DATA", bundle.parent), patch.object(
                    prepare_graph, "urlopen", return_value=io.BytesIO(b"truncated")):
                with self.assertRaisesRegex(ValueError, "downloaded cora.content"):
                    prepare_graph.prepare("cora")
            self.assertEqual(list(bundle.parent.iterdir()), [])


class SubmissionTests(unittest.TestCase):
    def use_bundle(self, bundle):
        fixture(bundle)
        self.enterContext(patch.object(submit, "DATA", bundle.parent))
        self.enterContext(patch.object(submit, "FIXTURES", bundle.parent))

    def arguments(self, tmp):
        return ["--output", str(tmp / "run with spaces"),
                "--account", "AC2", "--jobs", "2"]

    def test_dry_run_is_read_only(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            bundle = tmp / "some space" / "cora"
            bundle.parent.mkdir()
            self.use_bundle(bundle)
            with patch.object(submit.subprocess, "run", side_effect=AssertionError("must not submit")), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(submit.main(self.arguments(tmp) + ["--dry-run"]), 0)
            self.assertEqual(out.getvalue().count("qsub "), 2)
            self.assertFalse((tmp / "run with spaces").exists())

    def test_qsub_argv_snapshot_and_partial_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            bundle = tmp / "cora"
            self.use_bundle(bundle)
            calls = []
            def fake(command, **kwargs):
                calls.append(command)
                self.assertFalse("shell" in kwargs and kwargs["shell"])
                self.assertTrue(Path(command[-1]).is_file())
                return submit.subprocess.CompletedProcess(command, 7 if len(calls) == 2 else 0, "job123\n", "")
            with patch.object(submit.shutil, "which", return_value="fake-qsub"), patch.object(submit.subprocess, "run", side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(submit.main(self.arguments(tmp)), 7)
            record = json.loads((tmp / "run with spaces/submission.json").read_text())
            self.assertEqual([job["state"] for job in record["jobs"]], ["submitted", "rejected"])
            variables = calls[0][calls[0].index("-v") + 1].split(",")
            self.assertIn("GCN_BUNDLE=" + str(bundle), variables)
            self.assertIn("GCN_VENV=" + str(ROOT / ".venv"), variables)
            for filename in ("pyproject.toml", "uv.lock"):
                self.assertEqual(record["source_files"][filename],
                                 hashlib.sha256((ROOT / filename).read_bytes()).hexdigest())
            self.assertEqual(calls[0][calls[0].index("-A") + 1], "AC2")

    def test_ambiguous_values_rejected(self):
        for value in ("a,b", "a\nb", "a\rb", "a\0b"):
            with self.assertRaises(ValueError):
                submit.env_value(value)
        self.assertEqual(submit.env_value("path with spaces"), "path with spaces")


if __name__ == "__main__":
    unittest.main()
