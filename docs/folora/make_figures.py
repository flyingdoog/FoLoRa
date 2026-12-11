#!/usr/bin/env python3
"""Figures of the FoLoRa README (matplotlib, white background), in the style of docs/tandem/make_figures.py.

Numbers: the paper's evaluation on a OnePlus 13T (Snapdragon 8 Elite) and a OnePlus 15 (Snapdragon 8 Elite Gen 5);
the loss curves are read from tools/folora/reference/.
usage: python docs/folora/make_figures.py      writes docs/folora/{step-cost,lamp2-accuracy,loss-lamp3}.svg
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(OUT, "..", "..", "tools", "folora", "reference")
BLUE, ORANGE, GRAY, LIGHT = "#2A78D6", "#EB6834", "#9AA0A6", "#C9CDD2"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "path", "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8, "xtick.color": "#444444", "ytick.color": "#222222", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.facecolor": "white", "svg.hashsalt": "folora",
})

# one optimizer step of 8 records (3,431 tokens), Qwen3.5-4B, LoRA r16, 8 threads, with the same CPU code in each path
PATHS = ["PyTorch on the CPU", "fused CPU operators\n(no NPU)", "FoLoRa\n(NPU + fused CPU ops)"]
STEP_S = [361.0, 251.4, 62.4]        # OnePlus 13T, mean of two rounds
JOULE_PER_TOKEN = [0.90, 0.71, 0.23]  # OnePlus 15, on battery, idle power subtracted

# LaMP-2 dev accuracy (%): base model, best MeZO adapter of the sweep, FoLoRa on the phone, two GPU seeds
LAMP2 = [("Qwen3.5-2B", 31.79, 37.86, 58.96, 58.96, 57.95),
         ("Qwen3-4B", 36.85, 36.99, 57.51, 58.24, 57.66),
         ("Llama-3.2-3B", 32.23, 34.83, 61.13, 61.27, 61.13)]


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


def lamp2_accuracy(path):
    fig, ax = plt.subplots(figsize=(8.0, 3.1))
    series = [("base model", GRAY), ("MeZO (best of sweep)", LIGHT), ("FoLoRa (phone NPU)", BLUE),
              ("GPU, seed 0", ORANGE), ("GPU, seed 1", "#F4A582")]
    w = 0.16
    for i, (name, *vals) in enumerate(LAMP2):
        for j, (v, (label, c)) in enumerate(zip(vals, series)):
            x = i + (j - 2) * w
            ax.bar(x, v, width=w * 0.92, color=c, label=label if i == 0 else None)
            ax.text(x, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2,
                    color="#222222" if j == 2 else "#555555", fontweight="bold" if j == 2 else None)
    ax.set_xticks(range(len(LAMP2)))
    ax.set_xticklabels([m[0] for m in LAMP2], fontsize=9.5)
    ax.set_ylim(0, 75)
    ax.set_ylabel("LaMP-2 dev accuracy (%)", fontsize=9)
    style(ax)
    ax.legend(loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def load(path):
    by = {}
    for line in open(os.path.join(path, "steps.jsonl")):
        r = json.loads(line) if line.strip() else {}
        if "step" in r:
            by[r["step"]] = r["loss"]
    return [by[k] for k in sorted(by)]


def smooth(v, k=15):
    out = []
    for i in range(len(v)):
        w = v[max(0, i - k + 1):i + 1]
        out.append(sum(w) / len(w))
    return out


def loss_lamp3(path):
    runs = [("GPU, seed 0", os.path.join(REF, "gpu", "LaMP_3-Qwen3.5-4B-r0"), ORANGE, "-"),
            ("GPU, seed 1", os.path.join(REF, "gpu", "LaMP_3-Qwen3.5-4B-r1"), "#F4A582", "-"),
            ("FoLoRa, OnePlus 13T", os.path.join(REF, "lt3-P1"), BLUE, "-"),
            ("FoLoRa, OnePlus 15", os.path.join(REF, "lt3-P2"), "#1B4F91", "--")]
    fig, ax = plt.subplots(figsize=(8.0, 3.0))
    for label, d, c, ls in runs:
        v = smooth(load(d))
        ax.plot(range(1, len(v) + 1), v, color=c, linestyle=ls, linewidth=1.4, label=label)
    ax.set_xlabel("optimizer step (LaMP-3 on Qwen3.5-4B, one epoch, 1.2M tokens)", fontsize=9)
    ax.set_ylabel("training loss\n(moving mean of 15 steps)", fontsize=9)
    ax.set_xlim(1, 388)
    ax.set_ylim(0.15, 0.55)
    style(ax)
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    for name, fn in (("step-cost", step_cost), ("lamp2-accuracy", lamp2_accuracy), ("loss-lamp3", loss_lamp3)):
        p = os.path.join(OUT, f"{name}.svg")
        fn(p)
        print("wrote", p)
