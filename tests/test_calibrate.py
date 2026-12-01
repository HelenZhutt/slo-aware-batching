import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from calibrate import select_calibration


FIELDS = (
    "seed", "scheduler", "model_name", "dataset_sha256", "arrival_rate",
    "token_budget", "ttft_p99", "token_tpot_p99", "requests_per_second", "goodput",
)


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


class CalibrationTests(unittest.TestCase):
    def test_selects_slos_capacity_and_best_budget(self):
        base = dict(seed=99, model_name="gpt2", dataset_sha256="abc", ttft_p99=1,
                    token_tpot_p99=.1, requests_per_second=1, goodput=.5,
                    token_budget="", scheduler="orca", arrival_rate=1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            unloaded, capacity, budget = (root / name for name in ("u.csv", "c.csv", "b.csv"))
            write_rows(unloaded, [base])
            write_rows(capacity, [
                {**base, "arrival_rate": 4, "requests_per_second": 3.5},
                {**base, "arrival_rate": 8, "requests_per_second": 4.2},
            ])
            write_rows(budget, [
                {**base, "scheduler": "sarathi", "token_budget": 32,
                 "goodput": 3.0, "token_tpot_p99": .08},
                {**base, "scheduler": "sarathi", "token_budget": 64,
                 "goodput": 3.0, "token_tpot_p99": .06},
                {**base, "scheduler": "sarathi", "token_budget": 128,
                 "goodput": 2.9, "token_tpot_p99": .04},
            ])
            selected = select_calibration(unloaded, capacity, budget)
        self.assertEqual(2.0, selected["ttft_slo"])
        self.assertEqual(.2, selected["tpot_slo"])
        self.assertEqual(4.2, selected["capacity_rps"])
        self.assertEqual(64, selected["sarathi_budget"])

    def test_rejects_reported_seed_in_calibration(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.csv"
            write_rows(path, [{
                "seed": 0, "scheduler": "orca", "model_name": "gpt2",
                "dataset_sha256": "abc", "arrival_rate": 1, "token_budget": "",
                "ttft_p99": 1, "token_tpot_p99": .1,
                "requests_per_second": 1, "goodput": 1,
            }])
            with self.assertRaisesRegex(ValueError, "non-99"):
                select_calibration(path, path, path)


if __name__ == "__main__":
    unittest.main()
