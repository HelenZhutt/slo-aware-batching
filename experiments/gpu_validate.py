"""One GPU invocation: compile, strict correctness tests, baseline gates, step profile.

Usage: python -m experiments.gpu_validate --output-dir benchmark-results/gpu-check
Dependencies: requirements-engine.txt, pycuda, matplotlib; nvcc and a CUDA GPU.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter
import unittest

from engine.factory import EngineConfig, create_engine
from interfaces import EventKind, Request, RequestState
from metrics import compute_metrics
from scheduler import FixedBudget, OrcaScheduler, SarathiScheduler, SloAwareScheduler, StaticScheduler
from sim import run_simulation
from .profile_step_time import run_profile


def strict_tests(output_dir):
    # These modules otherwise use FastOps, even on a machine with a visible GPU.
    os.environ["MINITORCH_TEST_BACKEND"] = "cuda"
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        "tests.test_ragged_attention", "tests.test_gpt2", "tests.test_scheduler",
        "tests.test_slo_scheduler", "tests.test_wall_clock"])
    with (output_dir / "correctness.log").open("w") as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = {"tests_run": result.testsRun, "failures": len(result.failures),
              "errors": len(result.errors), "skips": [(str(test), why) for test, why in result.skipped]}
    (output_dir / "correctness.json").write_text(json.dumps(report, indent=2) + "\n")
    if not result.wasSuccessful() or result.skipped or not result.testsRun:
        raise RuntimeError(f"GPU correctness gate failed or skipped tests: {report}; see correctness.log")
    print(f"Passed {result.testsRun} correctness tests, zero skips", flush=True)


def baseline_gates(config, output_dir):
    """Pretrained/device-KV oracle checks; these short traces are not benchmarks."""
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    reference = GPT2LMHeadModel.from_pretrained("gpt2", torch_dtype=torch.float32).eval()
    texts = ["The quick brown fox jumps over the lazy dog because",
             "Hello", "In a distant galaxy, a small spacecraft was exploring the stars.",
             "The capital of France is"]
    prompts = {str(i): tokenizer(text)["input_ids"] for i, text in enumerate(texts)}
    lengths = {str(i): n for i, n in enumerate((4, 1, 3, 2))}
    expected = {}
    with torch.no_grad():
        for rid, prompt in prompts.items():
            tokens = list(prompt)
            for _ in range(lengths[rid]):
                tokens.append(int(reference(torch.tensor([tokens])).logits[0, -1].argmax()))
            expected[rid] = tokens[len(prompt):]
    del reference
    prompt_file = output_dir / "prompts.json"
    prompt_file.write_text(json.dumps(prompts, indent=2) + "\n")
    config = EngineConfig(**{**asdict(config), "prompt_file": str(prompt_file)})
    factories = [("static", lambda: StaticScheduler(2)), ("orca", lambda: OrcaScheduler(2))]
    factories += [(f"sarathi-{budget}", lambda b=budget: SarathiScheduler(2, FixedBudget(b)))
                  for budget in (2, 3, 7, 64)]
    factories += [("slo", lambda: SloAwareScheduler(2, max_budget=64, tpot_target="token")),
                  ("slo-fcfs", lambda: SloAwareScheduler(2, max_budget=64, order="fcfs")),
                  ("slo-no-reject", lambda: SloAwareScheduler(2, max_budget=64, reject=False)),
                  ("slo-fixed", lambda: SloAwareScheduler(2, budget_policy=FixedBudget(64))),
                  ("sarathi-3-repeat", lambda: SarathiScheduler(2, FixedBudget(3)))]
    reports = []
    for name, make in factories:
        print(f"Baseline correctness: {name}", flush=True)
        engine = create_engine(config, 2)
        scheduler = make()
        scheduler_seconds = {method: 0.0 for method in ("submit", "expire", "plan", "update")}

        def timed(method, original):
            def call(*args, **kwargs):
                start = perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    scheduler_seconds[method] += perf_counter() - start
            return call

        for method in scheduler_seconds:
            setattr(scheduler, method, timed(method, getattr(scheduler, method)))
        # Loose SLOs keep every request eligible for token-by-token oracle checks.
        requests = [Request(rid, 0, len(prompt), lengths[rid], ttft_slo=3600, tpot_slo=3600)
                    for rid, prompt in prompts.items()]
        try:
            before = engine.forward_calls
            result = run_simulation(requests, scheduler, engine, output_dir / f"{name}.events.jsonl",
                                    clock_mode="wall")
            if engine.output_tokens != expected:
                raise RuntimeError(f"{name}: generated tokens differ from HuggingFace")
            if any(r.state != RequestState.FINISHED for r in requests) or engine.cache.free_slots != 2:
                raise RuntimeError(f"{name}: requests or KV slots did not reach clean terminal states")
            timestamps = [event.timestamp for event in result.events]
            if timestamps != sorted(timestamps):
                raise RuntimeError(f"{name}: non-monotonic event timestamps")
            if engine.forward_calls - before != result.steps:
                raise RuntimeError(f"{name}: a scheduler plan used more than one forward")
            for rid in prompts:
                indices = [e.token_index for e in result.events
                           if e.kind == EventKind.TOKEN and e.request_id == rid]
                if indices != list(range(1, lengths[rid] + 1)):
                    raise RuntimeError(f"{name}: missing/duplicate token events")
            report = {"scheduler": name, "steps": result.steps, "forward_calls": engine.forward_calls - before,
                      "scheduler_seconds": scheduler_seconds, "outputs": engine.output_tokens,
                      "metrics": compute_metrics(requests, result.events).to_dict(),
                      "metadata": engine.metadata, "oracle_match": True,
                      "note": "Correctness fixture with loose SLOs; not calibrated performance."}
            (output_dir / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
            reports.append(report)
        finally:
            engine.cache.close()
    (output_dir / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark-results/gpu-check"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("output directory must be empty; choose a new directory for each GPU run")
    if not shutil.which("nvcc"):
        parser.error("nvcc not found; use a CUDA development environment, not only a driver")
    if args.repeats < 1:
        parser.error("repeats must be positive")
    with (output / "hardware.txt").open("w") as stream:
        subprocess.run(["nvidia-smi"], stdout=stream, stderr=subprocess.STDOUT, check=True)
        subprocess.run(["nvcc", "--version"], stdout=stream, stderr=subprocess.STDOUT, check=True)
    print("Compiling CUDA kernels", flush=True)
    with (output / "compile.log").open("w") as stream:
        subprocess.run(["bash", "kernels/compile_cuda.sh"], stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    print("Running strict GPU correctness gates (logs: correctness.log)", flush=True)
    strict_tests(output)
    config = EngineConfig(engine="minitorch", model_name="gpt2", backend="cuda",
                          attention="cuda", model_seed=99, prompt_seed=99, warmup_steps=20)
    baseline_dir = output / "baselines"
    baseline_dir.mkdir()
    baseline_gates(config, baseline_dir)
    fits = run_profile(config, output / "profile", repeats=args.repeats, plot=True)
    (output / "SUCCESS.json").write_text(json.dumps({"status": "passed", "fit": fits["all"]}, indent=2) + "\n")
    print(f"All GPU gates and step profiling passed: {output}", flush=True)


if __name__ == "__main__":
    main()
