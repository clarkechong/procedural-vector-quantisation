"""Summarize measured numerical-map synthesis, screening, and hardware cost."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np

from experiments.synthesis.trellis_benchmark import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = json.loads((args.run / "confirmation/summary.json").read_text())["results"]
    selected = [r for r in results if "rank1" in r["name"] or r["name"].startswith("qtip")]
    labels = [r["name"].replace("-rank1", "") for r in selected]
    fig, ax = plt.subplots(figsize=(8, 4))
    xx = np.arange(len(selected))
    ax.errorbar(xx, [r["mse"] for r in selected], yerr=[r["ci95_halfwidth"] for r in selected],
                fmt="o", capsize=5)
    ax.axhline(.070, color="tab:red", ls="--", label="proposed acceptance threshold")
    ax.set(xticks=xx, xticklabels=labels, ylabel="fresh Gaussian MSE",
           title="Frozen L=16, k=2, n=256 two-pass tail-biting")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "quality.png", dpi=180)
    fig.savefig(args.out / "quality.svg")
    plt.close(fig)
    calib = list(csv.DictReader((args.run / "screening/scores.csv").open()))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for split, color in (("fit", "tab:gray"), ("unseen", "tab:blue")):
        rows = [r for r in calib if r["split"] == split]
        axes[0].scatter(np.exp([float(r["prediction"]) for r in rows]),
                        [float(r["mse"]) for r in rows], s=12, alpha=.5, label=split, c=color)
    axes[0].set(xlabel="statistical model predicted MSE", ylabel="measured trellis MSE",
                title="Broad quality is easier to predict", xscale="log", yscale="log")
    axes[0].legend()
    for stage, color in zip("abc", ("tab:blue", "tab:orange", "tab:green")):
        d = np.load(args.run / f"search-{stage}/trellis-errors.npz")
        ids, errors = d["full_ids"], d["full"].mean(1)
        short = {int(i):float(e) for i, e in zip(d["short_ids"],d["short"].mean(1))}
        good = errors < .1
        axes[1].scatter([short[int(i)] for i in ids[good]], errors[good], s=10, alpha=.5,
                        label=f"28{stage}", c=color)
    axes[1].set(xlabel="64-dimensional short trellis MSE", ylabel="256-dimensional selection MSE",
                title="Fine ranking still needs the full objective", ylim=(.065, .10))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(args.out / "screening.png", dpi=180)
    fig.savefig(args.out / "screening.svg")
    plt.close(fig)
    hardware_path = args.run / "hardware/measurements.csv"
    if not hardware_path.exists():
        return
    hw = list(csv.DictReader(hardware_path.open()))
    # A point is a compiled map plus lowering variant and launch configuration.
    frontiers = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, batch in zip(axes, (1, 64)):
        rows = [r for r in hw if int(r["batch"]) == batch]
        # Plot the fastest lowering of each program; retain all raw variants
        # in the frontier data. A logarithmic axis obscures this narrow range.
        names = list(dict.fromkeys(r["name"] for r in rows))
        best_rows = [min((r for r in rows if r["name"] == name), key=lambda r:float(r["median_ms"]))
                     for name in names]
        for row in best_rows:
            is_ref = row["name"].startswith("qtip")
            ax.scatter(float(row["median_ms"]), float(row["mse"]),
                       marker="*" if is_ref else "o", s=70 if is_ref else 35,
                       color="tab:red" if is_ref else "tab:blue")
            if "rank1" in row["name"] or is_ref:
                ax.annotate(row["name"].replace("-rank1", "").replace("-normalized", ""),
                            (float(row["median_ms"]),float(row["mse"])), xytext=(4,5),
                            textcoords="offset points", fontsize=8)
        frontier = [r for r in rows if not any(float(o["median_ms"]) <= float(r["median_ms"]) and
                    float(o["mse"]) <= float(r["mse"]) and
                    (float(o["median_ms"]) < float(r["median_ms"]) or float(o["mse"]) < float(r["mse"]))
                    for o in rows)]
        frontiers[str(batch)] = frontier
        ax.set(xlabel="fused decode + multiply median ms", ylabel="fresh Gaussian MSE",
               title=f"4096 × 4096 weights; activation batch {batch}")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        ax.margins(x=.22, y=.15)
    fig.tight_layout()
    fig.savefig(args.out / "hardware-frontier.png", dpi=180)
    fig.savefig(args.out / "hardware-frontier.svg")
    plt.close(fig)
    write_json(args.out / "frontier.json", dict(frontier=frontiers,
        caveat="Pareto membership uses sample means and median event timings; confidence intervals may overlap"))


if __name__ == "__main__":
    main()
