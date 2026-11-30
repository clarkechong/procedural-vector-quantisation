"""Synthetic source sensitivity, observed shuffle gains, and finite-sample diagnostics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from experiments.structure.analyze import csv_write
from experiments.structure.study import dump


def run(out):
    dest = out/"analysis"
    synthetic = json.loads((out/"fixtures/measurements.json").read_text())
    source_names = ("iid", "hetero", "ar-0.9", "rank-2", "gf16", "tilecopy")
    codec_names = sorted({r["codec"] for r in synthetic if r["projection"] in source_names})
    colors = {name: plt.get_cmap("tab20")(i/max(len(codec_names)-1, 1)) for i, name in enumerate(codec_names)}
    marker_list = ("o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "*", "p")
    markers = {name: marker_list[i % len(marker_list)] for i, name in enumerate(codec_names)}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, name in zip(axes.ravel(), source_names):
        group = [row for row in synthetic if row["projection"] == name]
        for codec in sorted({row["codec"] for row in group}):
            samples = [r for r in group if r["codec"] == codec]
            rate, nmse = np.mean([r["total_bpw"] for r in samples]), np.mean([r["nmse"] for r in samples])
            sem = np.std([r["nmse"] for r in samples], ddof=1)/np.sqrt(len(samples))
            ax.errorbar(rate, nmse, yerr=2.776445*sem, marker=markers[codec], markersize=5, capsize=3,
                        linestyle="none", color=colors[codec],
                        markerfacecolor="none" if "oracle" in codec or "exact" in codec else colors[codec])
        ax.axvline(2.10, color="black", alpha=.3, linestyle="--")
        ax.set(title=name, xlabel="actual total bpw", ylabel="SSE / source energy")
        ax.grid(alpha=.2)
    fig.suptitle("Independent planted sources: achieved points, five draws; t intervals across draws", fontsize=12)
    handles = [Line2D([], [], color=colors[name], marker=markers[name], linestyle="none", label=name,
                      markerfacecolor="none" if "oracle" in name or "exact" in name else colors[name]) for name in codec_names]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, .10, 1, .96))
    fig.savefig(dest/"synthetic-achieved-points.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    with (dest/"pairs.csv").open() as handle:
        pairs = list(csv.DictReader(handle))
    selection = json.loads((out/"full-projection-codecs.json").read_text())
    names = selection["structural_codecs"]
    controls = ("original", "global", "within-row", "within-column", "common-rows-columns", "tiles", "signs", "iid-matched", "hetero-matched", "covariance-matched")
    fig, axes = plt.subplots(1, max(len(names), 1), figsize=(7*max(len(names), 1), 4.8), squeeze=False)
    for ax, name in zip(axes[0], names):
        for model, split, label in (("smollm2", "development", "development"),
                                   ("smollm2", "heldout-development", "held-out SmolLM2"),
                                   ("llama2", "external-model-confirmation", "Llama-2")):
            medians, lower, upper = [], [], []
            for control in controls:
                samples = [r for r in pairs if r["challenger"] == name and r["model"] == model and r["split"] == split and
                           r["projection"] == "down_proj" and r["source"] == control and r["phase"] != "full" and float(r["cap"]) == 2.10]
                # One mean per matrix; three shuffle draws are not independent layers.
                layers = sorted({r["layer"] for r in samples})
                values = [np.mean([float(r["relative_gain"]) for r in samples if r["layer"] == layer])*100 for layer in layers]
                medians.append(float(np.median(values)) if values else np.nan)
                lower.append(float(np.min(values)) if values else np.nan)
                upper.append(float(np.max(values)) if values else np.nan)
            ax.errorbar(np.arange(len(controls)), medians, yerr=[np.array(medians)-lower, np.array(upper)-medians],
                        marker="o", linestyle="none", capsize=3, label=label)
        ax.axhline(0, color="black", linewidth=.8)
        ax.axhline(10, color="tab:green", linestyle="--", alpha=.5)
        ax.set(xticks=np.arange(len(controls)), xticklabels=controls, ylabel="relative NMSE improvement (%)", title=name)
        ax.tick_params(axis="x", labelrotation=65)
        ax.grid(axis="y", alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Regions: cap 2.10, median and layer range; actual pairwise rate flags in CSV")
    fig.tight_layout()
    fig.savefig(dest/"counterfactual-gains.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    diagnostics = json.loads((dest/"diagnostics.json").read_text())
    flattened = []
    for row in diagnostics:
        source, seed = row["source"].rsplit("-", 1)
        flattened.append(dict(matrix=row["matrix"], model=row["model"], split=row["split"], layer=row["layer"],
            projection=row["projection"], source=source, seed=int(seed), mean=row["mean"], rms=row["rms"],
            stable_rank=row["stable_rank"], rank1_energy=row["rank_energy"]["1"], rank16_energy=row["rank_energy"]["16"],
            covariance_effective_dimension=row["covariance"]["effective_dimension"],
            raw_column_lag1=row["lagged"]["raw"]["axis1-lag1"]["centered_correlation"],
            row_scaled_column_lag1=row["lagged"]["row_rms"]["axis1-lag1"]["centered_correlation"],
            raw_row_lag1=row["lagged"]["raw"]["axis0-lag1"]["centered_correlation"],
            linear_column_heldout_gain=row["heldout_predictors"]["axis1"]["relative_gain"],
            linear_row_heldout_gain=row["heldout_predictors"]["axis0"]["relative_gain"]))
    csv_write(dest/"structure-diagnostics.csv", flattened)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, model in zip(axes, ("smollm2", "llama2")):
        for source in ("original", "global", "within-row", "common-rows-columns", "iid-matched"):
            values = [r for r in flattened if r["model"] == model and r["source"] == source and r["projection"] == "down_proj" and r["split"] != "exposed-stress"]
            ax.scatter([r["stable_rank"] for r in values], [r["rank16_energy"] for r in values], s=24, alpha=.6, label=source)
        ax.set(title=model, xlabel="stable rank (finite region)", ylabel="top16 singular-value energy / total energy")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Weight spectra and same-shaped controls; diagnostics, not rate bounds")
    fig.tight_layout()
    fig.savefig(dest/"finite-sample-spectra.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
