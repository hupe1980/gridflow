"""Integrity checks for the study runner. Run with the oracle environment."""

import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import study_bench as study


class StudyTests(unittest.TestCase):
    def test_estimate_results_and_mismatch(self):
        for stride in (1, 7):
            samples = [
                study.estimate_sample(engine, stride, quick=True)
                for engine in study.ESTIMATE_PATHS
            ]
            for key in ("objective", "voltage"):
                self.assertEqual(len({s[key] for s in samples}), 1)
                changed = dict(samples[1])
                changed[key] = "changed"
                with (
                    patch.object(
                        study.subprocess,
                        "check_output",
                        side_effect=[json.dumps(samples[0]), json.dumps(changed)],
                    ),
                    self.assertRaisesRegex(ValueError, "estimate results differ"),
                ):
                    study.estimate_study(stride)

    def test_loading_readers_and_mismatch(self):
        full = study.loading_sample("branches", quick=True)
        narrow = study.loading_sample("loadings", quick=True)
        self.assertEqual(full["digest"], narrow["digest"])
        self.assertEqual(full["maximum"], narrow["maximum"])
        narrow["digest"] = "changed"
        with (
            patch.object(
                study.subprocess,
                "check_output",
                side_effect=[json.dumps(full), json.dumps(narrow)],
            ),
            self.assertRaisesRegex(ValueError, "results differ"),
        ):
            study.loading_study()

    def test_comparison_rejects_mismatches(self):
        for key in ["scenario", "node", "terminal", "supply", "success", "voltage"]:
            values = np.array([0.0, 1.0])
            with self.subTest(key=key), self.assertRaises(ValueError):
                study.compare({key: values}, key, values[::-1].copy(), False)
        ref = {"voltage": np.array([1.0])}
        study.compare(ref, "voltage", np.array([1.0000001]), False)
        with self.assertRaises(ValueError):
            study.compare(ref, "voltage", np.array([1.000002]), False)
        with self.assertRaises(ValueError):
            study.compare(ref, "voltage", np.array([1.0000001]), True)

    def test_unknown_workload_never_launches(self):
        with patch("subprocess.check_output") as launch:
            with self.assertRaises(ValueError):
                study.worker("billion", "pgm", 1, False)
            with self.assertRaises(ValueError):
                study.worker("hourly", "eager", -1, True)
            launch.assert_not_called()

    def test_identity_excludes_private_paths(self):
        with patch.dict("os.environ", {"HOME": "/private/example/user"}):
            build = study.identity()
        self.assertNotIn("/private/example", json.dumps(build))
        self.assertNotIn("hostname", build)
        self.assertNotIn("cwd", build)
        self.assertNotIn("logs", build)

    def test_release_uses_benchmark_interpreter(self):
        def build(args, **kwargs):
            self.assertEqual(args[args.index("--python") + 1], study.sys.executable)
            (Path(args[args.index("--out-dir") + 1]) / "test.whl").touch()

        with (
            patch.object(study.subprocess, "run", build),
            patch.object(study, "check_wheel", return_value="verified"),
        ):
            self.assertEqual(study.release_wheel({"dirty": False}), "verified")

    def test_stale_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "wrong.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("gridflow/__init__.py", b"old")
                archive.writestr("gridflow/fake.so", b"old")
            with self.assertRaisesRegex(ValueError, "differs"):
                study.check_wheel(wheel)

    def test_atomic_publication(self):
        build = dict(study.identity(), dirty=False)
        rows = []
        for case, steps in study.CASES.items():
            for threads in study.THREADS:
                for engine in study.engines(case):
                    samples = [
                        {
                            "seconds": n,
                            "steps": steps,
                            "fixture": case,
                            "checked_rows": steps * 1000,
                            "peak_rss_bytes": None,
                        }
                        for n in range(1, 8)
                    ]
                    summary = study.summarize(samples, None)
                    self.assertEqual(summary["median_s"], 4)
                    self.assertEqual(summary["iqr_s"], 3)
                    self.assertTrue(summary["rss_note"])
                    rows.append(
                        dict(
                            case=case,
                            threads=threads,
                            engine=engine,
                            steps_measured=steps,
                            checked_rows=steps * 1000,
                            verdict="pass",
                            fixture=case,
                            **summary,
                        )
                    )
        report = {"build": build, "quick": False, "wheel": "test", "results": rows}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(study, "identity", return_value=build),
        ):
            path = Path(tmp) / "bench.json"
            original = b'{"gridflow":"baseline"}'
            path.write_bytes(original)
            for change in (
                {"quick": True},
                {"wheel": None},
                {"results": rows[:-1]},
                {"build": dict(build, dirty=True)},
                {"build": dict(build, native="stale")},
            ):
                with self.assertRaises(ValueError):
                    study.publish(dict(report, **change), path)
                self.assertEqual(path.read_bytes(), original)
            with (
                patch.object(Path, "replace", side_effect=InterruptedError),
                self.assertRaises(InterruptedError),
            ):
                study.publish(report, path)
            self.assertEqual(path.read_bytes(), original)
            study.publish(report, path)
            self.assertEqual(json.loads(path.read_text())["study"], report)
            self.assertEqual(json.loads(path.read_text())["gridflow"], "baseline")
            with redirect_stderr(io.StringIO()) as log:
                study.drift([dict(rows[0], median_s=5)], rows)
            self.assertIn("10%", log.getvalue())

    def test_repeated_inputs_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "answers.npz")
            for case in study.CASES:
                ref = study.sample(case, "eager", 1, True, path)
                for engine in study.engines(case)[1:]:
                    result = study.sample(case, engine, 1, True, path)
                    self.assertEqual(result["fixture"], ref["fixture"])
                    self.assertEqual(result["checked_rows"], ref["checked_rows"])


if __name__ == "__main__":
    unittest.main()
