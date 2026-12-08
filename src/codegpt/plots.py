"""Figures for the README."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced",
                                                        "#2370cd", "#1757ac", "#0e3d7e"])


def _style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2)


def learning_curves(runs: list[Path], kn_val: float, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for i, run in enumerate(runs):
        h = json.loads((run / "history.json").read_text())
        c = h["config"]
        xs = [r["tokens"] / 1e6 for r in h["history"]]
        ys = [r["val_bpb"] for r in h["history"]]
        lab = f"GPT {c['n_layer']}x{c['n_embd']} ({h['params_total'] / 1e6:.1f} M parameters)"
        ax.plot(xs, ys, "-o", color=SERIES[i], lw=2, ms=4, label=lab)
        ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), textcoords="offset points",
                    xytext=(6, 0), ha="left", va="center", fontsize=8, color=INK)
    ax.axhline(kn_val, color=SERIES[len(runs)], lw=2, ls="--", label="Kneser-Ney trigram")
    ax.set_xlabel("training tokens seen (millions)", color=INK)
    ax.set_ylabel("validation bits per byte", color=INK)
    ax.set_ylim(0.8, 3.2)
    ax.set_xlim(left=-0.3, right=ax.get_xlim()[1] + 0.8)
    _style(ax)
    ax.legend(frameon=False, labelcolor=INK)
    ax.set_title("Validation loss during training (lower is better)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def by_category(results: dict, labels: list[str], out: Path) -> None:
    cats = list(results["models"][labels[0]]["by_category"])
    share = [results["models"][labels[0]]["by_category"][c]["share_of_bytes"] for c in cats]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    w = 0.8 / len(labels)
    x = np.arange(len(cats))
    for i, lab in enumerate(labels):
        v = [results["models"][lab]["by_category"][c]["bits_per_byte"] for c in cats]
        ax.bar(x + (i - (len(labels) - 1) / 2) * w, v, w - 0.03, color=SERIES[i], label=lab)
    ax.set_xticks(x, [f"{c}\n{100 * s:.0f}% of bytes" for c, s in zip(cats, share)], color=INK, fontsize=9)
    ax.set_ylabel("test bits per byte", color=INK)
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, labelcolor=INK)
    ax.set_title("Where the bits go: cost of each kind of Python token (lower is better)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _pick_function(files, max_lines: int = 20, min_lines: int = 12, max_cols: int = 84):
    for k, f in enumerate(files):
        lines = f.text.split("\n")
        for node in ast.walk(ast.parse(f.text)):
            if isinstance(node, ast.FunctionDef) and ast.get_docstring(node):
                n = node.end_lineno - node.lineno + 1
                block = lines[node.lineno - 1:node.end_lineno]
                if min_lines <= n <= max_lines and max(map(len, block)) <= max_cols:
                    return k, node.lineno - 1, block
    raise ValueError("no function of a suitable size")


def surprise(files, index, byte_bits, label: str, out: Path, vmax: float = 6.0) -> None:
    """Colour each character of a held-out function by how surprising the model found it."""
    k, first_line, block = _pick_function(files)
    text, bits = files[k].text, byte_bits[k]
    start = len("\n".join(text.split("\n")[:first_line]).encode()) + (1 if first_line else 0)
    width = max(map(len, block))
    grid = np.full((len(block), width), np.nan)
    pos = start
    for r, line in enumerate(block):
        for c, ch in enumerate(line):
            nb = len(ch.encode())
            grid[r, c] = np.nanmean(bits[pos:pos + nb])
            pos += nb
        pos += 1  # newline
    fig, ax = plt.subplots(figsize=(0.083 * width + 1.6, 0.2 * len(block) + 0.9))
    im = ax.imshow(np.clip(grid, 0, vmax), cmap=BLUES, vmin=0, vmax=vmax, aspect="auto",
                   interpolation="nearest")
    for r, line in enumerate(block):
        for c, ch in enumerate(line):
            if ch != " ":
                ax.text(c, r, ch, ha="center", va="center", family="monospace", fontsize=7.2,
                        color="white" if grid[r, c] > 0.62 * vmax else INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("bits per byte", color=INK2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=INK2)
    ax.set_title(f"{label} reading a held-out function ({index[k]['file']}): darker = harder to predict",
                 fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)
