"""Achieved rates, paired gains, shuffle interactions and clustered uncertainty."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.structure.study import CAPS, CONTROLS, dump


def local(name):
    return name.startswith(("scalar-", "trellis-", "vq-"))


def cluster_summary(rows, value="relative_gain"):
    defined = [r for r in rows if r.get(value) is not None]
    if not defined:
        return dict(count=0)
    layers = sorted({r["layer"] for r in defined})
    means = [np.mean([r[value] for r in defined if r["layer"] == layer]) for layer in layers]
    rng = np.random.default_rng(320900)
    bootstrap = np.mean(rng.choice(means, (10000, len(means)), replace=True), axis=1)
    return dict(count=len(defined), layers=layers, mean=float(np.mean([r[value] for r in defined])),
                median=float(np.median([r[value] for r in defined])),
                layer_cluster_bootstrap_mean_ci95=np.quantile(bootstrap, [.025, .975]).tolist() if len(layers) >= 2 else None,
                positive=sum(r[value] > 0 for r in defined),
                caveat="descriptive few-layer bootstrap; not population-level significance")


def csv_write(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def analyze(out):
    dest = out/"analysis"
    dest.mkdir(exist_ok=True)
    rows, diagnostics = [], []
    for phase in ("pilot", "confirmation", "full"):
        for path in sorted((out/phase).glob("*-l*.json")):
            obj = json.loads(path.read_text())
            rows.extend(dict(row, phase=phase) for row in obj["results"])
            for source, diagnostic in obj.get("diagnostics", {}).items():
                diagnostics.append(dict(matrix=obj["item"]["id"], model=obj["item"]["model"],
                    layer=obj["item"]["layer"], projection=obj["item"]["projection"], split=obj["item"]["split"],
                    source=source, **diagnostic["diagnostic"]))
    for path in sorted((out/"supplement").glob("*-l*.json")):
        obj = json.loads(path.read_text())
        rows.extend(dict(row, phase="pilot") for row in obj["results"])
    teacher_forcing = []
    for path in sorted((out/"supplement").glob("*-l*.json")):
        teacher_forcing.extend(json.loads(path.read_text())["teacher_forcing"])
    csv_write(dest/"teacher-forcing-diagnostics.csv", teacher_forcing)
    csv_write(dest/"measurements.csv", rows)
    dump(dest/"diagnostics.json", diagnostics)
    contexts = {}
    for row in rows:
        key = (row["phase"], row["matrix"], row["source"], row["seed"])
        contexts.setdefault(key, []).append(row)
    pairs, best = [], []
    for key, group in contexts.items():
        for cap in CAPS:
            feasible = [r for r in group if r["total_bpw"] <= cap]
            baselines = [r for r in feasible if local(r["codec"])]
            if not baselines:
                best.append(dict(phase=key[0], matrix=key[1], source=key[2], seed=key[3], cap=cap, status="UNSUPPORTED"))
                continue
            base = min(baselines, key=lambda r: r["nmse"])
            winner = min(feasible, key=lambda r: r["nmse"])
            best.append(dict(phase=key[0], matrix=key[1], source=key[2], seed=key[3], cap=cap, status="PASS",
                             baseline=base["codec"], winner=winner["codec"], baseline_nmse=base["nmse"],
                             winner_nmse=winner["nmse"], baseline_bpw=base["total_bpw"], winner_bpw=winner["total_bpw"],
                             relative_gain=(base["nmse"]-winner["nmse"])/base["nmse"]))
            for candidate in feasible:
                if local(candidate["codec"]):
                    continue
                difference = base["nmse"]-candidate["nmse"]
                pairs.append(dict(phase=key[0], matrix=key[1], source=key[2], seed=key[3], cap=cap,
                    model=base["model"], layer=base["layer"], projection=base["projection"], split=base["split"],
                    baseline=base["codec"], challenger=candidate["codec"], baseline_nmse=base["nmse"],
                    challenger_nmse=candidate["nmse"], baseline_sse=base["sse"], challenger_sse=candidate["sse"],
                    energy=base["energy"], elements=base["elements"], baseline_bytes=base["total_bytes"], challenger_bytes=candidate["total_bytes"],
                    absolute_gain=difference, relative_gain=difference/base["nmse"],
                    baseline_bpw=base["total_bpw"], challenger_bpw=candidate["total_bpw"],
                    rate_gap=abs(base["total_bpw"]-candidate["total_bpw"]),
                    rate_matched=abs(base["total_bpw"]-candidate["total_bpw"]) <= .02))
    csv_write(dest/"pairs.csv", pairs)
    csv_write(dest/"best-at-caps.csv", best)
    indexed = {}
    for row in pairs:
        indexed.setdefault((row["phase"], row["matrix"], row["challenger"], row["cap"], row["source"]), []).append(row)
    interactions = []
    for pair in pairs:
        if pair["source"] != "original":
            continue
        for control in CONTROLS:
            shuffled = indexed.get((pair["phase"], pair["matrix"], pair["challenger"], pair["cap"], control), [])
            if not shuffled:
                continue
            interactions.append(dict(phase=pair["phase"], matrix=pair["matrix"], model=pair["model"],
                layer=pair["layer"], projection=pair["projection"], split=pair["split"], cap=pair["cap"],
                challenger=pair["challenger"], control=control, draws=len(shuffled), original_gain=pair["absolute_gain"],
                original_relative_gain=pair["relative_gain"], mean_control_gain=float(np.mean([r["absolute_gain"] for r in shuffled])),
                interaction=pair["absolute_gain"]-float(np.mean([r["absolute_gain"] for r in shuffled])),
                original_rate_matched=pair["rate_matched"], all_control_rates_matched=all(r["rate_matched"] for r in shuffled)))
    csv_write(dest/"interactions.csv", interactions)
    interaction_summaries = []
    groups = sorted({(r["phase"], r["model"], r["split"], r["projection"], r["challenger"], r["control"]) for r in interactions if r["cap"] == 2.10})
    for phase, model, split, projection, challenger, control in groups:
        group = [r for r in interactions if (r["phase"], r["model"], r["split"], r["projection"], r["challenger"], r["control"]) == (phase, model, split, projection, challenger, control) and r["cap"] == 2.10]
        interaction_summaries.append(dict(phase=phase, model=model, split=split, projection=projection,
            challenger=challenger, control=control, **cluster_summary(group, "interaction")))
    dump(dest/"interaction-summaries.json", interaction_summaries)
    summaries = []
    groups = sorted({(r["phase"], r["model"], r["split"], r["projection"], r["challenger"]) for r in pairs if r["source"] == "original" and r["cap"] == 2.10})
    for phase, model, split, projection, challenger in groups:
        selected = [r for r in pairs if (r["phase"], r["model"], r["split"], r["projection"], r["challenger"]) == (phase, model, split, projection, challenger) and r["source"] == "original" and r["cap"] == 2.10]
        matched = [r for r in selected if r["rate_matched"]]
        summaries.append(dict(phase=phase, model=model, split=split, projection=projection, challenger=challenger,
                              all_at_cap=cluster_summary(selected), matched=cluster_summary(matched),
                              pooled_baseline_sse=sum(r["baseline_sse"] for r in selected),
                              pooled_challenger_sse=sum(r["challenger_sse"] for r in selected),
                              pooled_original_energy=sum(r["energy"] for r in selected),
                              pooled_baseline_nmse=sum(r["baseline_sse"] for r in selected)/sum(r["energy"] for r in selected),
                              pooled_challenger_nmse=sum(r["challenger_sse"] for r in selected)/sum(r["energy"] for r in selected)))
    dump(dest/"summaries.json", summaries)
    cohort_aggregates = []
    cohorts = sorted({(r["phase"], r["model"], r["split"], r["challenger"]) for r in pairs if r["source"] == "original" and r["cap"] == 2.10})
    for phase, model, split, challenger in cohorts:
        group = [r for r in pairs if (r["phase"], r["model"], r["split"], r["challenger"]) == (phase, model, split, challenger) and r["source"] == "original" and r["cap"] == 2.10]
        types = sorted({r["projection"] for r in group})
        energy, elements = sum(r["energy"] for r in group), sum(r["elements"] for r in group)
        cohort_aggregates.append(dict(phase=phase, model=model, split=split, challenger=challenger,
            matrices=len(group), types=types, elements=elements, original_energy=energy,
            baseline_sse=sum(r["baseline_sse"] for r in group), challenger_sse=sum(r["challenger_sse"] for r in group),
            pooled_baseline_nmse=sum(r["baseline_sse"] for r in group)/energy,
            pooled_challenger_nmse=sum(r["challenger_sse"] for r in group)/energy,
            equal_matrix_baseline_nmse=float(np.mean([r["baseline_nmse"] for r in group])),
            equal_matrix_challenger_nmse=float(np.mean([r["challenger_nmse"] for r in group])),
            equal_type_baseline_nmse=float(np.mean([np.mean([r["baseline_nmse"] for r in group if r["projection"] == kind]) for kind in types])),
            equal_type_challenger_nmse=float(np.mean([np.mean([r["challenger_nmse"] for r in group if r["projection"] == kind]) for kind in types])),
            baseline_set_bpw=8*sum(r["baseline_bytes"] for r in group)/elements,
            challenger_set_bpw=8*sum(r["challenger_bytes"] for r in group)/elements,
            storage="sum of self-contained streams; every dictionary, basis and synthesized IR charged in each stream"))
    dump(dest/"cohort-aggregates.json", cohort_aggregates)
    invariance = []
    for row in rows:
        if row["source"] != "tiles" or row["codec"] != "trellis-1mad":
            continue
        original = next(r for r in rows if r["phase"] == row["phase"] and r["matrix"] == row["matrix"] and r["source"] == "original" and r["codec"] == row["codec"])
        relative = abs(original["sse"]-row["sse"])/max(original["sse"], 1e-300)
        invariance.append(dict(matrix=row["matrix"], phase=row["phase"], seed=row["seed"],
                               relative_sse_difference=relative, equal_bytes=original["total_bytes"] == row["total_bytes"], passed=relative < 1e-12))
    dump(dest/"tile-invariance.json", dict(status="PASS" if all(r["passed"] for r in invariance) else "FAIL", checks=invariance))
    # Primary test is fixed FFN down family, all predeclared confirmations, full matrices.
    primary = []
    for summary in summaries:
        if summary["phase"] != "full" or summary["projection"] != "down_proj":
            continue
        interaction = [r for r in interactions if r["phase"] == "full" and r["model"] == summary["model"] and r["split"] == summary["split"] and r["projection"] == "down_proj" and r["challenger"] == summary["challenger"] and r["control"] == "global" and r["cap"] == 2.10]
        stats = summary["matched"]
        primary.append(dict(**summary, matched_mean_global_interaction=float(np.mean([r["interaction"] for r in interaction])) if interaction else None,
            passes_gain=bool(stats.get("count", 0) >= 3 and stats["median"] >= .10 and stats["positive"] == stats["count"]),
            passes_interaction=bool(interaction and min(r["interaction"] for r in interaction) > 0 and all(r["original_rate_matched"] and r["all_control_rates_matched"] for r in interaction))))
    common = {r["challenger"] for r in primary if r["passes_gain"] and r["passes_interaction"] and r["model"] == "smollm2" and r["split"] == "development"}
    for model, split in (("smollm2", "heldout-development"), ("llama2", "external-model-confirmation")):
        common &= {r["challenger"] for r in primary if r["passes_gain"] and r["passes_interaction"] and r["model"] == model and r["split"] == split}
    panel_counts = {phase: len({r["matrix"] for r in rows if r["phase"] == phase}) for phase in ("pilot", "confirmation", "full")}
    complete = panel_counts == dict(pilot=21, confirmation=50, full=16)
    decision = ("PASS" if common else "DOES-NOT-PASS") if complete else "INCOMPLETE"
    dump(dest/"primary-decision.json", dict(status=decision, qualifying_families=sorted(common), panel_counts=panel_counts,
        question=">=10% matched-rate operational gain, positive relevant shuffle interaction, full down projections, dev/heldout/external consistency", comparisons=primary,
        scope="bounded tested codec/geometry families; no incompressibility claim; H3 not measured"))
    # Achieved points only. No interpolation advertised as a constructed codec.
    plot_names = ["trellis-1mad", "trellis-e28b", "trellis-1mad-k1", "trellis-1mad-k3", "trellis-1mad-k4",
                  "scalar-gaussian-b1-g256", "scalar-fitted-b2-g256", "scalar-gaussian-b3-g256", "scalar-gaussian-b4-g256",
                  "vq-adapted", "lowrank-r1", "predict-reset1", "klt-allocated", "dct16-trellis", "rht16-trellis"]
    plot_colors = {name: plt.get_cmap("tab20")(i/max(len(plot_names)-1, 1)) for i, name in enumerate(plot_names)}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    legend = {}
    for ax, phase in zip(axes, ("pilot", "full")):
        selected_rows = [r for r in rows if r["phase"] == phase and r["source"] == "original" and r["projection"] == "down_proj"]
        names = sorted({r["codec"] for r in selected_rows})
        for name in names:
            samples = [r for r in selected_rows if r["codec"] == name]
            if name not in plot_names:
                continue
            artist = ax.scatter([r["total_bpw"] for r in samples], [r["nmse"] for r in samples], s=18, alpha=.7, label=name, color=plot_colors[name])
            legend[name] = artist
        ax.axvline(2.10, color="black", linestyle="--", alpha=.4)
        ax.set(xlim=(.8, 4.3) if phase == "pilot" else (1.99, 2.10),
               ylim=(0, .45) if phase == "pilot" else (.06, .145),
               xlabel="actual total bits/weight", ylabel="SSE / original energy", title=f"{phase}: complete down-projection streams" if phase == "full" else "development regions: down projections")
        ax.grid(alpha=.2)
    fig.legend(list(legend.values()), list(legend), loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(.5, -.01))
    fig.tight_layout(rect=(0, .17, 1, 1))
    fig.savefig(dest/"achieved-rate-distortion.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    down_summaries = [r for r in summaries if r["phase"] == "full" and r["projection"] == "down_proj"]
    cohorts = [("smollm2", "development", "SmolLM2 development"), ("smollm2", "heldout-development", "SmolLM2 held-out"),
               ("llama2", "external-model-confirmation", "Llama-2 confirmation")]
    names = sorted({row["challenger"] for row in down_summaries})
    for j, name in enumerate(names):
        for i, (model, split, label) in enumerate(cohorts):
            values = [r["relative_gain"]*100 for r in pairs if r["phase"] == "full" and r["projection"] == "down_proj"
                      and r["source"] == "original" and r["cap"] == 2.10 and r["model"] == model and r["split"] == split and r["challenger"] == name]
            if not values:
                continue
            median = float(np.median(values))
            ax.errorbar(i+(j-(len(names)-1)/2)*.18, median, yerr=[[median-min(values)], [max(values)-median]],
                        marker="o", linestyle="none", capsize=4, color=plt.get_cmap("tab10")(j), label=name if i == 0 else None)
    ax.axhline(10, color="tab:green", linestyle="--", label="predeclared 10% threshold")
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(xticks=np.arange(len(cohorts)), xticklabels=[r[2] for r in cohorts],
           ylabel="relative NMSE improvement (%)", title="Full down projections: median and layer range at total cap 2.10")
    ax.grid(axis="y", alpha=.2)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(dest/"full-projection-gains.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    csv_write(dest/"synthetic-measurements.csv", json.loads((out/"fixtures/measurements.json").read_text()))
    print(json.dumps(dict(rows=len(rows), pairs=len(pairs), interactions=len(interactions), primary_status=decision, panel_counts=panel_counts, qualifying=sorted(common)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    analyze(parser.parse_args().out)
