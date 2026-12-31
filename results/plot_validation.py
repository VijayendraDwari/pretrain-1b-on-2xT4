#!/usr/bin/env python3
"""Render the Anvaya validation ledger, with a detail view of the continuation."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
with (root / "validation_curve.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
updates = [int(r["update"]) for r in rows]
tokens = [int(r["tokens"]) for r in rows]
nll = [float(r["nll"]) for r in rows]
if updates != sorted(set(updates)) or tokens != [u * 131072 for u in updates]:
    raise ValueError("Check update order and token counts")
x = [t / 1e9 for t in tokens]
i = updates.index(11445)
blue, green, ink, muted = "#2460a2", "#00766a", "#142d48", "#425a70"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "svg.hashsalt": "anvaya", "svg.fonttype": "none"})
fig = plt.figure(figsize=(12, 5.8), facecolor="#f7f9fc")
full = fig.add_axes([.065, .245, .465, .485])
detail = fig.add_axes([.625, .245, .345, .485])
fig.text(.04, .89, "Anvaya-1B   /   Validation NLL during pretraining",
         weight="bold", color=ink, size=20)
fig.text(.04, .82, "Fixed D1 validation sample of 131,072 tokens   •   Lower NLL is better",
         color=muted, size=12)
for ax, title in [(full, "Full trajectory"), (detail, "D2O continuation  ·  expanded scale")]:
    ax.set_title(title, loc="left", weight="bold", color=ink, pad=12, fontsize=12)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dde5ed")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6, colors=muted)
    ax.set_xlabel("Model-input tokens (billions)", labelpad=10, color=muted)
    ax.plot(x[i:], nll[i:], "o-", lw=2.3, ms=5, color=green)
    ax.scatter(x[i], nll[i], color=blue, s=42, zorder=4)
full.plot(x[:i+1], nll[:i+1], "o-", lw=2, ms=3, color=blue)
full.set(xlim=(-.03, x[-1]+.09), ylim=(2, 11.7), yticks=[2,4,6,8,10])
full.set_xticks([0, .5, 1, 1.5, 2, 2.5, 3])
detail.set_xlim(x[i]-.07, x[-1]+.07)
detail.set_ylim(min(nll[i:])-.012, max(nll[i:])+.015)
detail.set_xticks([1.5, 2, 2.5, 3])
for ax, j, dx, dy, align, color in [
        (full, 0, 9, -3, "left", blue), (full, i, -2, 14, "right", blue),
        (full, -1, -3, 14, "right", green),
        (detail, i, 8, 6, "left", blue), (detail, -1, -15, -5, "right", green)]:
    label = f"{nll[j]:.5f}" if ax is detail or j == 0 else f"{x[j]:.2f}B"
    ax.annotate(label, (x[j], nll[j]), xytext=(dx, dy), textcoords="offset points",
                ha=align, color=color, weight="bold")
fig.text(.04, .066, f"Original run   {x[i]:.2f}B tokens", color=blue, weight="bold")
fig.text(.35, .066, f"Latest   {tokens[-1]:,} tokens   /   update {updates[-1]:,}   /   NLL {nll[-1]:.5f}",
         color=green, weight="bold")
fig.savefig(root / "validation_nll.svg", metadata={"Date": None})
fig.savefig(root / "validation_nll.png", dpi=160)
plt.close(fig)
