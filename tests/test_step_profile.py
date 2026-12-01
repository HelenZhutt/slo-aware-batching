"""Correctness of calibration fixtures and strict GPU gate accounting on CPU."""

import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from engine.factory import EngineConfig, create_engine
from experiments.gpu_validate import strict_tests
from experiments.profile_step_time import profile_case, run_profile
from model import generate_greedy_no_cache

CONFIG = EngineConfig(engine="minitorch", model_name="tiny", warmup_steps=0)


class StepProfileTests(unittest.TestCase):
    def test_mixed_fixture_matches_oracle_and_releases_slots_between_trials(self):
        engine = create_engine(CONFIG, 2)
        for trial in range(2):
            row = profile_case(engine, kind="mixed", prefix=4, decodes=1, chunk=3, trial=trial)
            self.assertEqual(row["tokens"], 4)
            self.assertGreater(row["seconds"], 0)
            self.assertEqual(engine.cache.free_slots, 2)
        for rid, prompt in engine.prompt_tokens.items():
            count = 2 if "decode" in rid else 1
            self.assertEqual(engine.output_tokens[rid], generate_greedy_no_cache(engine.model, prompt, count))

    def test_sweep_archives_only_measured_steps_and_refuses_stale_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            run_profile(CONFIG, output, max_slots=2, prefixes=(0,), chunks=(1, 3),
                        repeats=2, case_warmup=1)
            with (output / "steps.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            # Two decode, two prefill, two mixed shapes; two measured trials each.
            self.assertEqual(len(rows), 12)
            self.assertEqual({int(row["trial"]) for row in rows}, {0, 1})
            fits = json.loads((output / "fits.json").read_text())
            self.assertEqual(fits["all"]["samples"], 12)
            self.assertEqual(json.loads((output / "metadata.json").read_text())["config"]["model_name"], "tiny")
            with self.assertRaisesRegex(ValueError, "empty"):
                run_profile(CONFIG, output)

    def test_gpu_gate_fails_if_a_required_test_is_skipped(self):
        class Unavailable(unittest.TestCase):
            @unittest.skip("GPU unavailable")
            def test_gpu(self):
                pass

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Unavailable)
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ), patch.object(
                unittest.defaultTestLoader, "loadTestsFromNames", return_value=suite):
            with self.assertRaisesRegex(RuntimeError, "failed or skipped"):
                strict_tests(Path(temp))
            result = json.loads((Path(temp) / "correctness.json").read_text())
            self.assertEqual(len(result["skips"]), 1)


if __name__ == "__main__":
    unittest.main()
