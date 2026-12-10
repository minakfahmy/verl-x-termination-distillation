import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import score_pilot_apptainer as runner


class ApptainerPreparationTests(unittest.TestCase):
    def test_cgroups_require_finite_effective_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = root / "job_123" / "step"
            child.mkdir(parents=True)
            for name, value in runner.CEILINGS.items():
                (child.parent / name).write_text(str(value))
                (child / name).write_text("max")
            (child / "cpu.max").write_text("200000 100000")
            limits = runner.cgroup_limits(root, "/job_123/step")
            self.assertEqual(limits["pids.max"], 128)
            self.assertEqual(limits["cpu_quota"], 2)
            (child / "cpu.max").write_text("max 100000")
            with self.assertRaisesRegex(ValueError, "kernel cpuset"):
                runner.cgroup_limits(root, "/job_123/step")
            (child / "cpuset.cpus.effective").write_text("5,7")
            self.assertEqual(runner.cgroup_limits(root, "/job_123/step")["cpuset_cpus"], 2)
            (child.parent / "pids.max").write_text("max")
            with self.assertRaisesRegex(ValueError, "pids.max"):
                runner.cgroup_limits(root, "/job_123/step")
            with self.assertRaisesRegex(ValueError, "cgroup v2"):
                runner.cgroup_location("2:memory:/job_123\n")

    def test_benchmark_and_each_arm_are_hash_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = [f"Mbpp/{i}" for i in range(20)]
            dataset = root / "dataset.jsonl"
            dataset.write_text("\n".join(json.dumps({"task_id": tid}) for tid in ids))
            samples = {}
            for arm in ("baseline", "distilled"):
                path = root / f"{arm}.jsonl"
                path.write_text("\n".join(json.dumps({"task_id": tid, "solution": arm}) for tid in ids))
                samples[arm] = runner.digest(path)
            record = {"tasks": 20, "max_new_tokens": 256, "decoding": "greedy", "dtype": "torch.bfloat16",
                      "jobs": {"baseline": "2528353", "distilled": "2599850"},
                      "slurm": {"job_id": "2599850", "state": "COMPLETED", "exit_code": "0:0"},
                      "sha256": {"manifest": runner.MANIFEST_SHA,
                                 **{f"{arm}_samples": digest for arm, digest in samples.items()}}}
            evidence = root / "pair.json"
            evidence.write_text(json.dumps(record))
            with patch.object(runner, "DATASET_SHA", runner.digest(dataset)), patch.object(runner, "SAMPLE_SHA", samples):
                runner.check_pair(dataset, root, evidence)
                record["jobs"]["distilled"] = "9876543"
                record["slurm"]["job_id"] = "9876543"
                record["sha256"]["baseline_raw"] = "77b8cff79d364a44affffb63bbadaec63081b18197e66a54ea704d355ee5591a"
                evidence.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, "independently checked"):
                    runner.check_pair(dataset, root, evidence, full_job="9876543", evidence_sha="wrong")
                self.assertEqual(runner.check_pair(dataset, root, evidence, full_job="9876543",
                                                   evidence_sha=runner.digest(evidence)), samples)
                (root / "distilled.jsonl").write_text("tampered")
                with self.assertRaisesRegex(ValueError, "distilled: staged sample hash"):
                    runner.check_pair(dataset, root, evidence, full_job="9876543",
                                      evidence_sha=runner.digest(evidence))

    def test_probe_evidence_has_same_image_and_intact_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            log = directory / "probe/container.log"
            log.parent.mkdir()
            log.write_text("inert")
            evidence = directory / "execution.json"
            evidence.write_text(json.dumps({"mode": "probe", "sif_sha256": "pin",
                                            "results_sha256": {},
                                            "isolation_logs_sha256": {"probe": runner.digest(log)}}))
            self.assertEqual(runner.verify_probe(evidence, "pin"), runner.digest(evidence))
            log.write_text("tampered")
            with self.assertRaisesRegex(ValueError, "intact inert-probe"):
                runner.verify_probe(evidence, "pin")
