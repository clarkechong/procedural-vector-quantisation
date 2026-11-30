"""Counterfactual power audit on independent planted-source draws."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.structure import codecs
from experiments.structure.sources import CONTROL_SEEDS, counterfactual, gf_support, synthetic
from experiments.structure.study import dump, record


def run(out):
    torch.set_num_threads(2)
    gate = json.loads((out/"fixtures/gate.json").read_text())
    if gate["status"] != "PASS":
        raise RuntimeError("numerical fixture gate closed")
    rows = []
    dest = out/"fixtures/counterfactuals"
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("iid", "ar-0.9", "rank-2", "gf16", "tilecopy"):
        for draw in range(320000, 320005):
            x, _ = synthetic(name, draw)
            train, _ = synthetic(name, draw+10000)
            for kind, seed in [("original", 0)]+[(kind, seed) for kind in ("global", "within-row", "common-rows-columns", "tiles") for seed in CONTROL_SEEDS]:
                if kind == "original":
                    y, info, trained = x, {}, train
                else:
                    y, info = counterfactual(x, kind, seed)
                    trained, _ = counterfactual(train, kind, seed)
                folder = dest/f"{name}-{draw}"
                folder.mkdir(exist_ok=True)
                np.savez_compressed(folder/f"{kind}-{seed}.npz", **{key: value for key, value in info.items() if isinstance(value, np.ndarray)})
                cases = {"trellis-1mad": lambda: codecs.trellis(y)}
                if name in ("iid", "ar-0.9"):
                    basis, mean, eigen = codecs.fit_klt(trained)
                    cases["klt-allocated"] = lambda: codecs.klt(y, basis, mean, eigenvalues=eigen)
                elif name == "rank-2":
                    cases["lowrank"] = lambda: codecs.lowrank(y, 2)
                elif name == "gf16":
                    cases["support-vq-oracle"] = lambda: codecs.vq(y, table=gf_support().astype(np.float32)-7.5)
                elif name == "tilecopy":
                    alpha = codecs.fit_predictor(trained)
                    cases["predict-fitted-reset4"] = lambda: codecs.predictive(y, alpha, 4)
                context = dict(matrix=f"synthetic-controls-{name}-{draw}", source=kind, seed=seed,
                               split="synthetic-counterfactual", model="synthetic", layer=draw, projection=name)
                for codec, function in cases.items():
                    start = time.perf_counter()
                    payload = function()
                    rows.append(record(out, context, codec, payload, y, time.perf_counter()-start))
            print(f"counterfactual power {name} draw{draw} complete", flush=True)
    dump(dest/"measurements.json", rows)
    summary = []
    for name in ("iid", "ar-0.9", "rank-2", "gf16", "tilecopy"):
        for draw in range(320000, 320005):
            samples = [r for r in rows if r["projection"] == name and r["layer"] == draw]
            original = [r for r in samples if r["source"] == "original"]
            base = next(r for r in original if r["codec"] == "trellis-1mad")
            candidate = next(r for r in original if r["codec"] != "trellis-1mad")
            original_gain = base["nmse"]-candidate["nmse"]
            interactions = {}
            for kind in ("global", "within-row", "common-rows-columns", "tiles"):
                gains = []
                for seed in CONTROL_SEEDS:
                    b = next(r for r in samples if r["source"] == kind and r["seed"] == seed and r["codec"] == "trellis-1mad")
                    c = next(r for r in samples if r["source"] == kind and r["seed"] == seed and r["codec"] != "trellis-1mad")
                    gains.append(b["nmse"]-c["nmse"])
                interactions[kind] = dict(control_gains=gains, difference_in_differences=original_gain-float(np.mean(gains)))
            summary.append(dict(source=name, draw=draw, challenger=candidate["codec"], relative_gain=original_gain/base["nmse"],
                baseline_bpw=base["total_bpw"], challenger_bpw=candidate["total_bpw"],
                matched_rate=abs(base["total_bpw"]-candidate["total_bpw"]) <= .02, interactions=interactions))
    fitted_prediction = [r["relative_gain"] for r in summary if r["source"] == "tilecopy"]
    dump(dest/"summary.json", dict(status="PASS" if min(fitted_prediction) > 0 else "FAMILY-BLIND", comparisons=summary,
        fitted_causal_predictor_positive_on_all_draws=bool(min(fitted_prediction) > 0),
        known_limits="GF support oracle has charged dictionary and may miss total cap; IID KLT false-positive/null behavior preserved; no universal detector claim"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
