"""Run the fixed final-evaluation matrix after GPU calibration.

One invocation covers one model. Run it once for gpt2 and once for gpt2-medium;
keeping their output directories separate also prevents accidental aggregation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

from benchmark import BenchmarkConfig, run_benchmarks


MAIN_LOADS = (0.25, 0.50, 0.75, 0.90, 1.00, 1.10)
STRESS_LOADS = (0.75, 1.00)
REPORTED_SEEDS = (0, 1, 2)


def _systems(
    loads: Iterable[float], seeds: Iterable[int], *, capacity_rps: float,
    sarathi_budget: int, common: dict[str, object], arrival_mode: str = "poisson",
) -> list[BenchmarkConfig]:
    configs = []
    for load in loads:
        rate = load * capacity_rps
        for seed in seeds:
            for scheduler in ("static", "orca", "sarathi", "slo"):
                configs.append(BenchmarkConfig(
                    scheduler, rate, seed, token_budget=(
                        sarathi_budget if scheduler == "sarathi" else None
                    ), arrival_mode=arrival_mode, capacity_rps=capacity_rps, **common,
                ))
    return configs


def build_suite(
    experiment: str, *, capacity_rps: float, sarathi_budget: int,
    budget_sweep: Iterable[int], slo_multipliers: Iterable[float],
    base_ttft_slo: float, base_tpot_slo: float, common: dict[str, object],
    main_loads: Iterable[float] = MAIN_LOADS,
    stress_loads: Iterable[float] = STRESS_LOADS,
    reported_seeds: Iterable[int] = REPORTED_SEEDS,
) -> dict[str, list[BenchmarkConfig]]:
    """Return named matrices so tests/dry-runs can audit every configuration."""
    main_loads = tuple(main_loads)
    stress_loads = tuple(stress_loads)
    reported_seeds = tuple(reported_seeds)
    matrices: dict[str, list[BenchmarkConfig]] = {}
    if experiment in {"main", "all"}:
        matrices["main"] = _systems(
            main_loads, reported_seeds, capacity_rps=capacity_rps,
            sarathi_budget=sarathi_budget, common=common,
        )
    if experiment in {"bursty", "all"}:
        matrices["bursty"] = _systems(
            stress_loads, reported_seeds, capacity_rps=capacity_rps,
            sarathi_budget=sarathi_budget, common=common, arrival_mode="bursty",
        )
    if experiment in {"budget", "all"}:
        matrices["budget"] = [
            BenchmarkConfig(
                "sarathi", capacity_rps, seed, token_budget=budget,
                capacity_rps=capacity_rps, **common,
            )
            for seed in (*reported_seeds, 99)
            for budget in budget_sweep
        ]
    if experiment in {"slo-tightness", "all"}:
        matrices["slo-tightness"] = [
            BenchmarkConfig(
                scheduler, load * capacity_rps, seed,
                token_budget=sarathi_budget if scheduler == "sarathi" else None,
                capacity_rps=capacity_rps,
                ttft_slo=base_ttft_slo * multiplier,
                tpot_slo=base_tpot_slo * multiplier,
                **{key: value for key, value in common.items()
                   if key not in {"ttft_slo", "tpot_slo"}},
            )
            for multiplier in slo_multipliers
            for load in stress_loads
            for seed in reported_seeds
            for scheduler in ("static", "orca", "sarathi", "slo")
        ]
    if experiment in {"adaptive-ablation", "all"}:
        variants = (
            {},
            {"slo_adaptive_budget": False},
            {"slo_order": "fcfs"},
            {"slo_reject": False},
        )
        matrices["adaptive-ablation"] = [
            BenchmarkConfig(
                "slo", load * capacity_rps, seed, capacity_rps=capacity_rps,
                **common, **variant,
            )
            for load in stress_loads
            for seed in reported_seeds
            for variant in variants
        ]
    return matrices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "experiment",
        choices=("main", "bursty", "budget", "slo-tightness", "adaptive-ablation", "all"),
    )
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", choices=("gpt2", "gpt2-medium"))
    parser.add_argument("--calibration", type=Path,
                        help="JSON emitted by calibrate.py; explicit values override it")
    parser.add_argument("--capacity-rps", type=float)
    parser.add_argument("--ttft-slo", type=float,
                        help="primary absolute TTFT SLO (normally 2x unloaded P99)")
    parser.add_argument("--tpot-slo", type=float,
                        help="primary absolute token-level TPOT SLO")
    parser.add_argument("--sarathi-budget", type=int)
    parser.add_argument("--budget-sweep", nargs="+", type=int, default=(16, 32, 64, 128, 256))
    parser.add_argument("--slo-multipliers", nargs="+", type=float, default=(1.5, 2.0, 3.0))
    parser.add_argument("--main-loads", nargs="+", type=float, default=MAIN_LOADS)
    parser.add_argument("--stress-loads", nargs="+", type=float, default=STRESS_LOADS)
    parser.add_argument("--seeds", nargs="+", type=int, default=REPORTED_SEEDS)
    parser.add_argument("--slo-tpot-target", choices=("mean", "token"), default="token")
    parser.add_argument("--num-requests", type=int, default=1000)
    parser.add_argument("--max-slots", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark-results/final"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    selected = {}
    if args.calibration is not None:
        selected = json.loads(args.calibration.read_text(encoding="utf-8"))
        expected_dataset = selected.get("dataset_sha256")
        if expected_dataset:
            with args.dataset.open("rb") as stream:
                actual_dataset = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual_dataset != expected_dataset:
                parser.error("dataset contents do not match the calibration JSON checksum")
    model = args.model or selected.get("model_name")
    capacity_rps = args.capacity_rps or selected.get("capacity_rps")
    ttft_slo = args.ttft_slo or selected.get("ttft_slo")
    tpot_slo = args.tpot_slo or selected.get("tpot_slo")
    sarathi_budget = args.sarathi_budget or selected.get("sarathi_budget")
    unloaded_ttft = selected.get("unloaded_p99_ttft")
    unloaded_tpot = selected.get("unloaded_p99_token_tpot")
    if model not in {"gpt2", "gpt2-medium"}:
        parser.error("--model is required unless calibration JSON supplies it")
    if any(value is None for value in (capacity_rps, ttft_slo, tpot_slo, sarathi_budget)):
        parser.error("capacity, TTFT/TPOT SLOs, and Sarathi budget are required")
    capacity_rps = float(capacity_rps)
    ttft_slo = float(ttft_slo)
    tpot_slo = float(tpot_slo)
    sarathi_budget = int(sarathi_budget)
    if capacity_rps <= 0 or ttft_slo <= 0 or tpot_slo <= 0:
        parser.error("capacity and SLO values must be positive")
    if sarathi_budget < args.max_slots:
        parser.error("Sarathi budget must be at least max-slots")
    if any(budget < args.max_slots for budget in args.budget_sweep):
        parser.error("every swept budget must be at least max-slots")
    if any(load <= 0 for load in (*args.main_loads, *args.stress_loads)):
        parser.error("every normalized load must be positive")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("--seeds must not contain duplicates")

    common: dict[str, object] = {
        "num_requests": args.num_requests,
        "max_slots": args.max_slots,
        "source": "sharegpt",
        "dataset": str(args.dataset),
        "engine": "minitorch",
        "model_name": model,
        "backend": "cuda",
        "attention": "cuda",
        "execution_mode": "ragged",
        "clock_mode": "wall",
        "warmup_steps": 20,
        "ttft_slo": ttft_slo,
        "tpot_slo": tpot_slo,
        "slo_max_budget": max(args.budget_sweep),
        "slo_tpot_target": args.slo_tpot_target,
    }
    matrices = build_suite(
        args.experiment, capacity_rps=capacity_rps,
        sarathi_budget=sarathi_budget, budget_sweep=args.budget_sweep,
        slo_multipliers=args.slo_multipliers,
        base_ttft_slo=float(unloaded_ttft) if unloaded_ttft is not None else ttft_slo / 2.0,
        base_tpot_slo=float(unloaded_tpot) if unloaded_tpot is not None else tpot_slo / 2.0,
        common=common, main_loads=args.main_loads,
        stress_loads=args.stress_loads, reported_seeds=args.seeds,
    )
    for name, configs in matrices.items():
        destination = args.output_dir / model / name
        print(f"{name}: {len(configs)} runs -> {destination}")
        if not args.dry_run:
            run_benchmarks(configs, destination, resume=False)


if __name__ == "__main__":
    main()
