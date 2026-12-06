"""Trace-sensitivity study on a GPU-calibrated mock engine.

Each trace family is calibrated with the same protocol as the GPU runs
(seed 99): SLOs = 2x unloaded P99 with one slot, capacity = Sarathi
throughput under overload, Sarathi budget = best goodput on seed 99.
Then static / Orca / tuned Sarathi / SLO-aware run at 0.75, 1.0, 1.1 x
capacity on seeds 0-2.

Usage: python trace_robustness.py REPO_DIR OUTPUT_CSV [NUM_REQUESTS]
"""
from __future__ import annotations

import csv
import random
import statistics
import sys
from pathlib import Path

REPO = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(REPO))

from benchmark import BenchmarkConfig, _make_scheduler  # noqa: E402
from engine.mock_engine import MockEngine  # noqa: E402
from interfaces import Request  # noqa: E402
from metrics import compute_metrics  # noqa: E402
from sim import run_simulation  # noqa: E402
from workload import generate_arrival_times  # noqa: E402

# Global linear fit of the real MiniTorch GPT-2 engine (docs/gpu_validation.md).
A, B = 1.140332449, 0.005079379
SLOTS = 4
CTX = 1024
BUDGETS = (16, 32, 64, 128, 256)
LOADS = (0.75, 1.0, 1.1)
SEEDS = (0, 1, 2)


def lognormal(rng, median, sigma, lo, hi):
    return max(lo, min(hi, round(rng.lognormvariate(0.0, sigma) * median)))


def lengths(family: str, n: int, rng: random.Random) -> list[tuple[int, int]]:
    out = []
    while len(out) < n:
        i = len(out)
        if family == "sharegpt-like":
            p, o = lognormal(rng, 256, 1.0, 1, 2048), lognormal(rng, 64, 0.8, 1, 512)
        elif family == "short-prompt":
            p, o = lognormal(rng, 32, 0.5, 1, 256), lognormal(rng, 64, 0.8, 1, 512)
        elif family == "long-prompt":
            p, o = lognormal(rng, 600, 0.2, 256, 900), lognormal(rng, 64, 0.8, 1, 120)
        elif family == "heavy-tail":
            p, o = lognormal(rng, 128, 2.0, 1, 1000), lognormal(rng, 64, 1.5, 1, 512)
        elif family == "long-short-short":
            long_ = i % 3 == 0
            p = lognormal(rng, 700 if long_ else 48, 0.1, 1, 900)
            o = lognormal(rng, 64, 0.3, 1, 120)
        elif family == "phase-shift":
            # First half long prompts, second half short prompts.
            long_ = i < n // 2
            p = lognormal(rng, 600 if long_ else 32, 0.2, 1, 900)
            o = lognormal(rng, 64, 0.5, 1, 120)
        elif family == "bursty":
            p, o = lognormal(rng, 256, 1.0, 1, 2048), lognormal(rng, 64, 0.8, 1, 512)
        else:
            raise ValueError(family)
        if p + o <= CTX:
            out.append((p, o))
    return out


FAMILIES = ("sharegpt-like", "short-prompt", "long-prompt", "heavy-tail",
            "long-short-short", "phase-shift", "bursty")


def trace(family, n, rate, seed, ttft=None, tpot=None):
    rng = random.Random(seed)
    mode = "bursty" if family == "bursty" else "poisson"
    arrivals = generate_arrival_times(n, rate, rng, mode)
    reqs = []
    for k, ((p, o), t) in enumerate(zip(lengths(family, n, random.Random(seed + 7919)), arrivals)):
        row = dict(id=f"r{k:06d}", arrival_time=t, prompt_len=p, output_len=o)
        if ttft is not None:
            row.update(ttft_slo=ttft, tpot_slo=tpot)
        reqs.append(Request(**row))
    return reqs


def run(family, scheduler, rate, seed, n, ttft=None, tpot=None, budget=None,
        slots=SLOTS, **slo):
    cfg = BenchmarkConfig(scheduler, rate, seed, n, max_slots=slots,
                          token_budget=budget, engine_a=A, engine_b=B, **slo)
    reqs = trace(family, n, rate, seed, ttft, tpot)
    res = run_simulation(reqs, _make_scheduler(cfg), MockEngine(slots, A, B))
    return compute_metrics(reqs, res.events).to_dict()


def calibrate(family, n):
    # Unloaded: one slot, very low rate, Sarathi B=64 (as in the GPU protocol).
    m = run(family, "sarathi", 1e-7, 99, min(n, 100), budget=64, slots=1)
    ttft, tpot = 2 * m["ttft_p99"], 2 * m["token_tpot_p99"]
    cap = run(family, "sarathi", 10.0, 99, n, ttft, tpot, budget=64)["requests_per_second"]
    best = max(BUDGETS, key=lambda b: run(family, "sarathi", cap, 99, n, ttft, tpot,
                                          budget=b)["goodput"])
    return ttft, tpot, cap, best


def main():
    out_path = Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    rows = []
    for fam in FAMILIES:
        ttft, tpot, cap, best = calibrate(fam, n)
        print(f"{fam}: TTFT SLO {ttft:.2f}s TPOT SLO {tpot:.2f}s cap {cap:.4f} r/s B*={best}")
        systems = [("static", {}), ("orca", {}), (f"sarathi-{best}", {"budget": best}),
                   ("slo", {"slo_tpot_target": "token"}),
                   ("slo-noreject", {"slo_tpot_target": "token", "slo_reject": False}),
                   ("slo-fcfs", {"slo_tpot_target": "token", "slo_order": "fcfs"})]
        for load in LOADS:
            for seed in SEEDS:
                for name, kw in systems:
                    sched = name.split("-")[0]  # sarathi-B / slo-variant
                    m = run(fam, sched, load * cap, seed, n, ttft, tpot, **kw)
                    rows.append(dict(family=fam, load=load, seed=seed, system=name,
                                     capacity=cap, ttft_slo=ttft, tpot_slo=tpot,
                                     goodput_norm=m["goodput"] / cap,
                                     goodput_p99_norm=m["goodput_p99_tpot"] / cap,
                                     attain=m["slo_attainment_rate"],
                                     reject=m["rejection_rate"],
                                     ttft_p99=m["ttft_p99"], token_tpot_p99=m["token_tpot_p99"]))
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Compact summary: mean normalized goodput per family x load x system.
    print("\nfamily,load,system,goodput/cap(mean),attain(mean),reject(mean)")
    key = lambda r: (r["family"], r["load"], r["system"] if r["system"].startswith("slo") else r["system"].split("-")[0])
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    for (fam, load, sysname), rs in groups.items():
        print(f"{fam},{load},{sysname},"
              f"{statistics.mean(r['goodput_norm'] for r in rs):.3f},"
              f"{statistics.mean(r['attain'] for r in rs):.3f},"
              f"{statistics.mean(r['reject'] for r in rs):.3f}")


if __name__ == "__main__":
    main()
