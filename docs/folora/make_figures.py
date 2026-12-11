#!/usr/bin/env python3
"""Figures of the FoLoRa README (matplotlib, white background), in the style of docs/tandem/make_figures.py.

Numbers: the paper's evaluation on a OnePlus 13T (Snapdragon 8 Elite) and a OnePlus 15 (Snapdragon 8 Elite Gen 5).
usage: python docs/folora/make_figures.py      writes docs/folora/step-cost.svg
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
BLUE, GRAY, LIGHT = "#2A78D6", "#9AA0A6", "#C9CDD2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "path", "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8, "xtick.color": "#444444", "ytick.color": "#222222", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "svg.hashsalt": "folora",
})

# one optimizer step of 8 records (3,431 tokens), Qwen3.5-4B, LoRA r16, 8 threads, with the same CPU code in each path
PATHS = ["PyTorch on the CPU", "fused CPU operators\n(no NPU)", "FoLoRa\n(NPU + fused CPU ops)"]
STEP_S = [361.0, 251.4, 62.4]        # OnePlus 13T, mean of two rounds
JOULE_PER_TOKEN = [0.90, 0.71, 0.23]  # OnePlus 15, on battery, idle power subtracted

def style(ax, grid="y"):
    ax.grid(axis=grid, color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def step_cost(path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 2.9))
    colors = [GRAY, LIGHT, BLUE]
    for ax, vals, fmt, label in ((a1, STEP_S, "{:.0f} s", "time per training step (s), OnePlus 13T"),
                                 (a2, JOULE_PER_TOKEN, "{:.2f} J", "energy per token (J), OnePlus 15")):
        ys = range(len(PATHS))
        ax.barh(ys, vals, height=0.6, color=colors)
        for y, v in zip(ys, vals):
            r = vals[y] / vals[-1]
            ax.text(v + max(vals) * 0.02, y, fmt.format(v) + ("" if y == len(vals) - 1 else f" ({r:.1f}×)"),
                    va="center", fontsize=8.5, color="#222222")
        ax.set_xlim(0, max(vals) * 1.35)
        ax.set_yticks(list(ys))
        ax.set_yticklabels(PATHS if ax is a1 else [""] * len(PATHS), fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(label, fontsize=9)
        style(ax, "x")
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    for name, fn in (("step-cost", step_cost),):
        p = os.path.join(OUT, f"{name}.svg")
        fn(p)
        print("wrote", p)
