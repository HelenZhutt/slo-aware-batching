"""Redraw poster result charts with a Times New Roman visual style."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "figures" / "poster" / "gpt2" / "main" / "aggregated_plot_data.csv"
OUT = ROOT / "figures" / "poster" / "revised"

COLORS = {
    "Static": "#3572A5",
    "Orca": "#F28E2B",
    "Sarathi (B=16)": "#3A923A",
    "SLO-aware": "#C41230",
}
MARKERS = {"Static": "o", "Orca": "s", "Sarathi (B=16)": "^", "SLO-aware": "D"}
ORDER = list(COLORS)


def load_chart(name: str):
    points = {series: [] for series in ORDER}
    with SOURCE.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["chart"] == name and row["series"] in points:
                points[row["series"]].append(
                    (float(row["x"]), float(row["mean"]), float(row["ci95"]))
                )
    return points


def draw(name: str, ylabel: str, filename: str, legend_loc: str):
    points = load_chart(name)
    fig, ax = plt.subplots(figsize=(6.4, 4.15), dpi=220)
    for series in ORDER:
        values = sorted(points[series])
        ax.errorbar(
            [v[0] for v in values],
            [v[1] for v in values],
            yerr=[v[2] for v in values],
            color=COLORS[series],
            marker=MARKERS[series],
            linewidth=2.1,
            markersize=6,
            capsize=3,
            label=series,
        )
    ax.set_xlabel("Normalized offered load", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xticks([0.75, 1.0, 1.1])
    ax.set_ylim(bottom=0)
    ax.tick_params(labelsize=10)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=9, loc=legend_loc, frameon=True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
    fig.tight_layout(pad=0.8)
    fig.savefig(OUT / filename, facecolor="white")
    plt.close(fig)


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
    })
    OUT.mkdir(parents=True, exist_ok=True)
    draw("goodput", "Goodput (requests/s)", "goodput.png", "upper center")
    draw("p99_ttft", "P99 TTFT (s)", "p99_ttft.png", "upper left")
    draw("p99_tpot", "P99 inter-token latency (s)", "p99_tpot.png", "lower left")


if __name__ == "__main__":
    main()
