"""Render the paper's step-time figure from the archived GPU measurements."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "benchmark-results/aws-gpu-validation-20261130/aws-gpu-check-01/profile"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, default=PROFILE)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/assets/step_time.png")
    args = parser.parse_args()

    with (args.profile_dir / "steps.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    tokens = np.array([int(row["tokens"]) for row in rows])
    seconds = np.array([float(row["seconds"]) for row in rows])
    fit = json.loads((args.profile_dir / "fits.json").read_text())["all"]
    # Check that the archived fit describes this exact sample set.
    b, a = np.polyfit(tokens, seconds, 1)
    predicted = a + b * tokens
    errors = seconds - predicted
    r_squared = 1 - np.sum(errors ** 2) / np.sum((seconds - seconds.mean()) ** 2)
    np.testing.assert_allclose(
        [a, b, r_squared],
        [fit["a_seconds"], fit["b_seconds_per_token"], fit["r_squared"]],
        rtol=1e-8, atol=1e-10,
    )
    if len(rows) != fit["samples"]:
        raise ValueError("sample count differs from archived fit")

    plt.rcParams.update({"font.size": 9, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(3.5, 2.75), layout="constrained")
    for kind, color, marker in (
        ("decode", "#0072B2", "o"),
        ("prefill", "#D55E00", "^"),
        ("mixed", "#009E73", "s"),
    ):
        indices = [i for i, row in enumerate(rows) if row["kind"] == kind]
        ax.scatter(tokens[indices], seconds[indices], s=14, alpha=0.55,
                   color=color, marker=marker, linewidths=0, label=kind.capitalize())
    x_fit = np.array([0, tokens.max()])
    ax.plot(x_fit, a + b * x_fit, color="#222222", linestyle="--",
            linewidth=1.2, label="Linear fit")
    ax.text(0.04, 0.96,
            rf"$T(N) = {a:.3f} + {b:.5f}N$ s" + "\n"
            + rf"$R^2 = {r_squared:.3f}$; RMSE = {np.sqrt(np.mean(errors ** 2)) * 1000:.0f} ms",
            transform=ax.transAxes, va="top", fontsize=8)
    ax.set(xlabel="Tokens per step", ylabel="Step time (s)",
           xlim=(-5, tokens.max() + 10), ylim=(1.05, 2.8))
    ax.set_xticks([0, 64, 128, 192, 256])
    ax.grid(alpha=0.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=400, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    shapes = {tuple(row[key] for key in ("kind", "prefix", "decodes", "prefill_tokens"))
              for row in rows}
    print(f"Verified {len(rows)} samples / {len(shapes)} shapes; "
          f"T(N) = {a:.9f} + {b:.9f} N; R² = {r_squared:.6f}")
    print(args.output)
    print(args.output.with_suffix(".svg"))


if __name__ == "__main__":
    main()
