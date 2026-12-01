"""Profile synchronized engine steps, reusing one loaded model across all shapes.

Run on a GPU with ``python -m experiments.profile_step_time``. CPU/tiny mode
exists for validating the harness; its timings are not GPU calibration data.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

from engine.factory import EngineConfig, create_engine
from interfaces import BatchPlan, Request
from scheduler.step_time import StepTimeModel


@contextmanager
def time_components(engine):
    """Host elapsed time including synchronization/copies, not CUDA-event compute."""
    totals = {"forward_seconds": 0.0, "attention_cache_seconds": 0.0}
    model = engine.model
    original_forward = model.forward_ragged
    original_attention = engine.cache.append_and_attend if engine.cache.on_device else None

    def forward(*args, **kwargs):
        start = perf_counter()
        try:
            return original_forward(*args, **kwargs)
        finally:
            totals["forward_seconds"] += perf_counter() - start

    def attention(*args, **kwargs):
        start = perf_counter()
        try:
            return original_attention(*args, **kwargs)
        finally:
            totals["attention_cache_seconds"] += perf_counter() - start

    model.forward_ragged = forward
    if original_attention is not None:
        engine.cache.append_and_attend = attention
    try:
        yield totals
    finally:
        # Remove the temporary instance overrides, restoring the class methods.
        del model.forward_ragged
        if original_attention is not None:
            del engine.cache.append_and_attend


def profile_case(engine, *, kind, prefix, decodes, chunk, trial):
    """Prime real requests outside timing, then execute exactly one measured plan."""
    tag = f"{kind}-{prefix}-{decodes}-{chunk}-{trial}"
    prime, measured = [], []
    for index in range(decodes):
        rid = f"{tag}-decode-{index}"
        # A decode needs a preceding prefill, even in the shortest-prefix case.
        history = max(1, prefix)
        engine.register(Request(rid, 0, history, 2))
        prime.append((rid, 0, history))
        measured.append((rid, history, 1))
    if chunk:
        rid = f"{tag}-prefill"
        engine.register(Request(rid, 0, prefix + chunk, 1))
        if prefix:
            prime.append((rid, 0, prefix))
        measured.append((rid, prefix, chunk))
    if prime:
        engine.execute(BatchPlan(prime))
    plan = BatchPlan(measured)
    before = engine.forward_calls
    with time_components(engine) as components:
        result = engine.execute(plan)
    if engine.forward_calls != before + 1:
        raise RuntimeError("a measured plan must use exactly one ragged forward")
    if engine.cache.free_slots != engine.max_slots:
        raise RuntimeError("profile trial leaked resident slots")
    return {"kind": kind, "prefix": prefix, "decode_prefix": max(1, prefix) if decodes else 0,
            "decodes": decodes, "prefill_tokens": chunk, "rows": len(measured),
            "tokens": plan.total_tokens, "trial": trial, "seconds": result.duration,
            **components,
            "engine_other_seconds": max(0.0, result.duration - components["forward_seconds"])}


def fit_rows(rows):
    """Use exactly the scheduler's estimator and retain fit-error diagnostics."""
    model = StepTimeModel()
    for row in rows:
        model.observe(row["tokens"], row["seconds"])
    errors = [row["seconds"] - model.predict(row["tokens"]) for row in rows]
    mean = sum(row["seconds"] for row in rows) / len(rows)
    residual = sum(error * error for error in errors)
    variance = sum((row["seconds"] - mean) ** 2 for row in rows)
    return {"samples": len(rows), "fitted": model.fitted,
            "a_seconds": model.a if model.fitted else None,
            "b_seconds_per_token": model.b if model.fitted else None,
            "r_squared": 1 - residual / variance if variance else None,
            "rmse_seconds": (residual / len(rows)) ** 0.5,
            "max_underprediction_seconds": max(0.0, max(errors)),
            "note": "Descriptive fit, not a guaranteed latency lower/upper bound."}


def run_profile(config, output_dir, *, max_slots=8, prefixes=(0, 128),
                chunks=(1, 2, 4, 8, 16, 32, 64, 128, 256), repeats=5,
                case_warmup=1, seed=99, plot=False):
    if config.execution_mode != "ragged":
        raise ValueError("step profiling requires ragged execution")
    if repeats < 1 or case_warmup < 0 or max_slots < 1:
        raise ValueError("repeats/slots must be positive; warmup must be nonnegative")
    if not prefixes or any(p < 0 for p in prefixes) or not chunks or any(c < 1 for c in chunks):
        raise ValueError("prefixes must be nonnegative and chunks positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise ValueError("output directory must be empty; keep each profile in a new directory")
    # Cache/model loading and the global warmup are excluded from samples.
    engine = create_engine(config, max_slots)
    limit = engine.model.config.n_positions
    if any(max(1, p) + 2 > limit or any(p + c + 1 > limit for c in chunks) for p in prefixes):
        raise ValueError("profile shape exceeds model context; reduce prefixes/chunks")
    cases = []
    for prefix in prefixes:
        cases.extend(("decode", prefix, n, 0) for n in range(1, max_slots + 1))
        cases.extend(("prefill", prefix, 0, chunk) for chunk in chunks)
        if max_slots > 1:
            cases.extend(("mixed", prefix, n, chunk)
                         for n in sorted({1, max_slots - 1}) for chunk in chunks)
    random.Random(seed).shuffle(cases)
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    metadata = {"engine": engine.metadata, "config": asdict(config), "seed": seed,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "max_slots": max_slots, "prefixes": list(prefixes), "chunks": list(chunks),
                "repeats": repeats, "case_warmup": case_warmup,
                "git_revision": revision, "git_dirty": dirty,
                "timing": "synchronized engine.execute wall time; priming excluded",
                "components": "forward includes attention_cache; attention_cache includes KV writes, "
                              "attention compute, allocation, and H2D/D2H copies, not pure GPU compute; "
                              "scheduler is excluded; CPU attention_cache is not instrumented"}
    # Include local changes/new files too, since a GPU run may use an rsynced PR.
    metadata["source_files_sha256"] = {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in ("experiments", "engine", "minitorch", "model", "scheduler", "kernels", "tests")
        for path in sorted(Path(folder).rglob("*"))
        if path.is_file() and path.suffix in {".py", ".cu", ".h", ".sh"}}
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rows = []
    try:
        with (output_dir / "steps.csv").open("w", newline="") as stream:
            writer = None
            for index, (kind, prefix, decodes, chunk) in enumerate(cases):
                print(f"[{index + 1}/{len(cases)}] {kind} prefix={prefix} decodes={decodes} chunk={chunk}",
                      flush=True)
                for trial in range(-case_warmup, repeats):
                    row = profile_case(engine, kind=kind, prefix=prefix, decodes=decodes,
                                       chunk=chunk, trial=trial)
                    if trial < 0:
                        continue
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
    finally:
        if engine.cache.on_device:
            engine.cache.close()
    fits = {"all": fit_rows(rows)}
    for kind, prefix, _, _ in cases:
        key = f"{kind}/prefix={prefix}"
        if key not in fits:
            fits[key] = fit_rows([r for r in rows if r["kind"] == kind and r["prefix"] == prefix])
    (output_dir / "fits.json").write_text(json.dumps(fits, indent=2) + "\n")
    if plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        label = f"{config.model_name} / {config.backend} / {config.attention} attention"
        if config.model_name == "tiny":
            label += " - random-weight harness smoke"
        fig.suptitle(label)
        for ax, kind in zip(axes, ("decode", "prefill", "mixed")):
            for prefix in prefixes:
                group = [r for r in rows if r["kind"] == kind and r["prefix"] == prefix]
                if group:
                    ax.scatter([r["tokens"] for r in group], [r["seconds"] * 1000 for r in group],
                               alpha=0.5, s=15, label=f"prefix {prefix}")
            ax.set(title=kind, xlabel="Tokens per step", ylabel="Synchronized step time (ms)")
            if ax.collections:
                ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "step_time.png", dpi=180)
        plt.close(fig)
    return fits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--attention", choices=("padded", "unpadded", "cuda"), default="cuda")
    parser.add_argument("--max-slots", type=int, default=8)
    parser.add_argument("--prefixes", type=int, nargs="+", default=[0, 128])
    parser.add_argument("--chunks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--case-warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark-results/step-profile"))
    args = parser.parse_args()
    config = EngineConfig(engine="minitorch", model_name=args.model, backend=args.backend,
                          attention=args.attention, model_seed=args.seed, prompt_seed=args.seed,
                          warmup_steps=args.warmup_steps)
    fits = run_profile(config, args.output_dir, max_slots=args.max_slots, prefixes=args.prefixes,
                       chunks=args.chunks, repeats=args.repeats, case_warmup=args.case_warmup,
                       seed=args.seed, plot=args.plot)
    print(json.dumps(fits, indent=2))


if __name__ == "__main__":
    main()
