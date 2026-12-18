#!/usr/bin/env python3
"""Plot the matmul_bench results.

Reads results.csv (written by ./matmul_bench) and produces a dark-themed,
publication-ready figure with two panels:

  Left : throughput (GFLOP/s, log scale) per optimisation stage and matrix size,
         annotated with wall time and speedup over the naive baseline.
  Right: OpenMP strong scaling, T(1 thread) / T(p threads), vs. ideal linear speedup.

It can also refresh the results table in README.md between the markers
<!-- RESULTS_TABLE_START --> and <!-- RESULTS_TABLE_END -->.

Usage:
    python3 plot_results.py [--csv results.csv] [--out speedup_benchmark.png]
                            [--dpi 300] [--update-readme README.md]
"""

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Dark surface and text inks, plus a categorical palette stepped for dark backgrounds.
SURFACE = "#191919"
TEXT = "#efefef"
TEXT_DIM = "#9c9c9c"
GRID = "#2e2e2e"
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05"]  # blue, orange, aqua, yellow

STAGES = [
    ("naive_ijk", "Naive (ijk)"),
    ("reordered_ikj", "Loop reorder (ikj)"),
    ("blocked", "Cache blocking"),
    ("blocked_omp", "Blocking + OpenMP (best thread count)"),
]

TABLE_START = "<!-- RESULTS_TABLE_START -->"
TABLE_END = "<!-- RESULTS_TABLE_END -->"


def load(path):
    df = pd.read_csv(path)
    required = {"kernel", "n", "threads", "time_s", "gflops", "speedup_vs_naive"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"error: {path} is missing columns: {sorted(missing)}")
    return df


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_DIM, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def best_row(df, n, kernel):
    """Row for (n, kernel); for the OpenMP kernel the fastest thread count."""
    rows = df[(df["n"] == n) & (df["kernel"] == kernel)]
    return rows.loc[rows["gflops"].idxmax()]


def plot_stages(ax, df):
    sizes = sorted(df["n"].unique())
    width = 0.19
    x = np.arange(len(sizes))

    for si, (kernel, label) in enumerate(STAGES):
        offsets = x + (si - 1.5) * (width + 0.02)
        rows = [best_row(df, n, kernel) for n in sizes]
        gflops = [r["gflops"] for r in rows]
        ax.bar(offsets, gflops, width, color=SERIES[si], label=label,
               edgecolor=SURFACE, linewidth=1.5, zorder=3)
        for xo, r in zip(offsets, rows):
            text = f"{r['time_s']:.3g} s\n{r['speedup_vs_naive']:.1f}\u00d7"
            if kernel == "blocked_omp":
                text += f"\n{int(r['threads'])} thr"
            ax.text(xo, r["gflops"] * 1.12, text, ha="center", va="bottom",
                    fontsize=7, color=TEXT, linespacing=1.15)

    ax.set_yscale("log")
    ymax = df["gflops"].max()
    ax.set_ylim(df["gflops"].min() * 0.6, ymax * 6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N = {n}" for n in sizes], color=TEXT, fontsize=10)
    ax.set_ylabel("Throughput (GFLOP/s, log scale)", color=TEXT, fontsize=10)
    ax.set_title("Optimisation stages", color=TEXT, fontsize=12, loc="left", pad=10)
    ax.set_xlabel("Bar labels: wall time, speedup vs. naive", color=TEXT_DIM, fontsize=8)
    leg = ax.legend(loc="upper left", fontsize=8, frameon=False, ncol=1)
    for t in leg.get_texts():
        t.set_color(TEXT)


def plot_scaling(ax, df):
    omp = df[df["kernel"] == "blocked_omp"]
    sizes = sorted(omp["n"].unique())
    threads_all = sorted(omp["threads"].unique())

    for i, n in enumerate(sizes):
        sub = omp[omp["n"] == n].sort_values("threads")
        base = sub[sub["threads"] == sub["threads"].min()].iloc[0]
        speedup = base["time_s"] / sub["time_s"]
        ax.plot(sub["threads"], speedup, marker="o", markersize=7, linewidth=2,
                color=SERIES[i % len(SERIES)], label=f"N = {n}",
                markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)

    tmin, tmax = min(threads_all), max(threads_all)
    ideal_x = np.array([tmin, tmax])
    ax.plot(ideal_x, ideal_x / tmin, linestyle="--", linewidth=1.5, color=TEXT_DIM,
            label="Ideal linear", zorder=2)

    ax.set_xticks(threads_all)
    ax.set_xlim(tmin - 0.4, tmax + 0.4)
    ax.set_ylim(0, tmax / tmin * 1.08)
    ax.set_xlabel("OpenMP threads", color=TEXT, fontsize=10)
    ax.set_ylabel(f"Speedup vs. {int(tmin)} thread", color=TEXT, fontsize=10)
    ax.set_title("Strong scaling (fixed problem size)", color=TEXT, fontsize=12,
                 loc="left", pad=10)
    leg = ax.legend(loc="upper left", fontsize=9, frameon=False)
    for t in leg.get_texts():
        t.set_color(TEXT)


def make_figure(df, out, dpi):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.8), facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [1.45, 1]})
    for ax in (ax1, ax2):
        style_axes(ax)
    plot_stages(ax1, df)
    plot_scaling(ax2, df)
    fig.suptitle("Dense DGEMM (double precision): optimisation stages and OpenMP scaling",
                 color=TEXT, fontsize=14, x=0.01, ha="left", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=dpi, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {out}")


def markdown_table(df):
    lines = [
        "| N | Kernel | Threads | Time (s) | GFLOP/s | Speedup vs. naive | Max abs. error |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    names = dict(STAGES)
    names["blocked_omp"] = "Blocking + OpenMP"
    order = {k: i for i, (k, _) in enumerate(STAGES)}
    d = df.assign(_o=df["kernel"].map(order)).sort_values(["n", "_o", "threads"])
    for _, r in d.iterrows():
        err = f"{r['max_abs_err']:.1e}" if "max_abs_err" in df.columns else "-"
        lines.append(
            f"| {int(r['n'])} | {names.get(r['kernel'], r['kernel'])} | {int(r['threads'])} "
            f"| {r['time_s']:.4f} | {r['gflops']:.2f} | {r['speedup_vs_naive']:.2f}\u00d7 | {err} |"
        )
    return "\n".join(lines)


def update_readme(path, table):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    start, end = text.find(TABLE_START), text.find(TABLE_END)
    if start == -1 or end == -1 or end < start:
        print(f"note: markers not found in {path}; README not updated")
        return
    new = text[: start + len(TABLE_START)] + "\n" + table + "\n" + text[end:]
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)
    print(f"updated results table in {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", default="results.csv")
    ap.add_argument("--out", default="speedup_benchmark.png")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--update-readme", metavar="README", default=None)
    args = ap.parse_args()

    df = load(args.csv)
    make_figure(df, args.out, args.dpi)
    table = markdown_table(df)
    if args.update_readme:
        update_readme(args.update_readme, table)
    else:
        print(table)


if __name__ == "__main__":
    main()
