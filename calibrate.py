"""Select frozen evaluation parameters from seed-99 GPU calibration summaries."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def _rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"calibration summary is empty: {path}")
    if any(int(row["seed"]) != 99 for row in rows):
        raise ValueError(f"calibration summary contains a non-99 seed: {path}")
    return rows


def _number(row: dict[str, str], field: str) -> float:
    value = float(row[field])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {field} in calibration summary")
    return value


def select_calibration(
    unloaded_summary: str | Path,
    capacity_summary: str | Path,
    budget_summary: str | Path,
    primary_multiplier: float = 2.0,
) -> dict[str, object]:
    unloaded = _rows(unloaded_summary)
    if len(unloaded) != 1:
        raise ValueError("unloaded summary must contain exactly one seed-99 configuration")
    unloaded_row = unloaded[0]
    unloaded_ttft = _number(unloaded_row, "ttft_p99")
    unloaded_tpot = _number(unloaded_row, "token_tpot_p99")
    if unloaded_ttft == 0 or unloaded_tpot == 0:
        raise ValueError("unloaded TTFT and token-level TPOT must be positive")

    capacity_rows = _rows(capacity_summary)
    capacity_row = max(capacity_rows, key=lambda row: _number(row, "requests_per_second"))
    capacity = _number(capacity_row, "requests_per_second")
    if capacity == 0:
        raise ValueError("calibrated capacity must be positive")

    budgets = [row for row in _rows(budget_summary) if row["scheduler"] == "sarathi"]
    if not budgets:
        raise ValueError("budget summary contains no Sarathi rows")
    budget_row = min(
        budgets,
        key=lambda row: (-_number(row, "goodput"), _number(row, "token_tpot_p99")),
    )
    model_names = {
        row.get("model_name", "")
        for row in [unloaded_row, capacity_row, budget_row]
        if row.get("model_name", "")
    }
    if len(model_names) > 1:
        raise ValueError("calibration summaries refer to different models")
    dataset_hashes = {
        row.get("dataset_sha256", "")
        for row in [unloaded_row, capacity_row, budget_row]
        if row.get("dataset_sha256", "")
    }
    if len(dataset_hashes) > 1:
        raise ValueError("calibration summaries refer to different dataset contents")

    return {
        "model_name": next(iter(model_names), None),
        "dataset_sha256": next(iter(dataset_hashes), None),
        "calibration_seed": 99,
        "unloaded_p99_ttft": unloaded_ttft,
        "unloaded_p99_token_tpot": unloaded_tpot,
        "primary_slo_multiplier": primary_multiplier,
        "ttft_slo": unloaded_ttft * primary_multiplier,
        "tpot_slo": unloaded_tpot * primary_multiplier,
        "capacity_rps": capacity,
        "capacity_source": {
            "scheduler": capacity_row["scheduler"],
            "arrival_rate": _number(capacity_row, "arrival_rate"),
        },
        "sarathi_budget": int(budget_row["token_budget"]),
        "sarathi_budget_goodput": _number(budget_row, "goodput"),
        "sarathi_budget_p99_tpot": _number(budget_row, "token_tpot_p99"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unloaded-summary", type=Path, required=True)
    parser.add_argument("--capacity-summary", type=Path, required=True)
    parser.add_argument("--budget-summary", type=Path, required=True)
    parser.add_argument("--primary-multiplier", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.primary_multiplier) or args.primary_multiplier <= 0:
        parser.error("primary multiplier must be finite and positive")
    selected = select_calibration(
        args.unloaded_summary, args.capacity_summary, args.budget_summary,
        args.primary_multiplier,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote frozen calibration to {args.output}")


if __name__ == "__main__":
    main()
