"""Draw the poster system overview as a publication-ready PNG."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT = Path(__file__).resolve().parents[1] / "figures" / "poster" / "system_overview.png"


def rounded_box(ax, x, y, width, height, color, title, body="", title_color="white"):
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.035",
        linewidth=2.2,
        edgecolor=color,
        facecolor="white",
        zorder=2,
    )
    ax.add_patch(box)
    band = FancyBboxPatch(
        (x, y + height * 0.66),
        width,
        height * 0.34,
        boxstyle="round,pad=0.018,rounding_size=0.035",
        linewidth=0,
        facecolor=color,
        zorder=3,
    )
    ax.add_patch(band)
    ax.text(
        x + width / 2,
        y + height * 0.83,
        title,
        ha="center",
        va="center",
        color=title_color,
        fontsize=19,
        fontweight="bold",
        zorder=4,
    )
    if body:
        ax.text(
            x + width / 2,
            y + height * 0.34,
            body,
            ha="center",
            va="center",
            color="#252525",
            fontsize=15,
            linespacing=1.35,
            zorder=4,
        )


def arrow(ax, x1, x2, y=0.5):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y),
            (x2, y),
            arrowstyle="-|>",
            mutation_scale=24,
            linewidth=2.6,
            color="#555555",
            zorder=1,
        )
    )


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    })
    fig, ax = plt.subplots(figsize=(12, 4.4), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rounded_box(
        ax,
        0.02,
        0.28,
        0.16,
        0.44,
        "#6D6E71",
        "ShareGPT trace",
        "Prompt lengths\nOutput lengths\nArrival times",
    )
    rounded_box(
        ax,
        0.225,
        0.28,
        0.16,
        0.44,
        "#8C8C8C",
        "Workload generator",
        "Matched requests\nControlled load\nFixed random seeds",
    )
    rounded_box(
        ax,
        0.43,
        0.17,
        0.21,
        0.66,
        "#C41230",
        "SLO-aware scheduler",
        "Adaptive token budget\nTTFT-slack ordering\nWaiting-request rejection",
    )
    rounded_box(
        ax,
        0.685,
        0.28,
        0.16,
        0.44,
        "#3B6F9C",
        "GPU inference",
        "Ragged batches\nGPU-resident KV cache\nChunked prefill",
    )
    rounded_box(
        ax,
        0.89,
        0.28,
        0.09,
        0.44,
        "#2E7D5B",
        "Metrics",
        "Goodput\nP99 TTFT\nP99 TPOT",
    )

    arrow(ax, 0.18, 0.225)
    arrow(ax, 0.385, 0.43)
    arrow(ax, 0.64, 0.685)
    arrow(ax, 0.845, 0.89)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
