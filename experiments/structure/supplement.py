"""Rank-only ablations and teacher-forcing gaps from completed pilot streams."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from experiments.structure import codecs
from experiments.structure.decoder import decode, frame, unframe
from experiments.structure.sources import counterfactual, covariance_control
from experiments.structure.storage import read_stream
from experiments.structure.study import array_sha, dump, record


def run(out):
    folder = out/"supplement"
    folder.mkdir(exist_ok=True)
    for path in sorted((out/"pilot").glob("*-l*.json")):
        target = folder/path.name
        if target.exists():
            continue
        obj = json.loads(path.read_text())
        item = obj["item"]
        inputs = np.load(out/"pilot/inputs"/f"{item['id']}.npz")
        original = (inputs["original_raw16"].astype(np.uint32) << 16).view(np.float32)
        train = inputs["train"]
        rows, gaps = [], []
        by_source = {}
        for row in obj["results"]:
            by_source.setdefault((row["source"], row["seed"]), []).append(row)
        for (kind, seed), samples in by_source.items():
            x = covariance_control(train, original.shape, seed)[0] if kind == "covariance-matched" else counterfactual(original, kind, seed)[0]
            if array_sha(x) != obj["diagnostics"][f"{kind}-{seed}"]["input_sha256"]:
                raise AssertionError("regenerated supplement source differs from frozen pilot source")
            for row in samples:
                if row["codec"].startswith("lowrank-r"):
                    begin = time.perf_counter()
                    meta, chunks, _ = unframe(read_stream(out/row["stream"]))
                    zero = frame(dict(codec="zero", shape=list(x.shape)), [])
                    meta.pop("cap", None)
                    payload = frame(dict(meta, diagnostic="rank-only"), [chunks[0], chunks[1], zero])
                    context = {key: row[key] for key in ("matrix", "source", "seed", "split", "model", "layer", "projection", "coverage")}
                    new = record(out, context, row["codec"].replace("lowrank-r", "lowrank-only-r"), payload, x, time.perf_counter()-begin)
                    new["shared_factor_fit_seconds_source"] = row["source_shared_preparation_seconds"]
                    new["adaptation"] = "same serialized factors as combined codec; no uncharged full-precision subtraction"
                    rows.append(new)
                elif row["codec"].startswith("predict-reset"):
                    payload = read_stream(out/row["stream"])
                    meta, _, _ = unframe(payload)
                    restored = decode(payload).astype(np.float64).reshape(-1, 256)
                    tiles = x.astype(np.float64).reshape(-1, 256)
                    indices = np.arange(len(tiles))
                    prior_true = np.vstack([np.zeros((1, 256)), tiles[:-1]])
                    prior_decoded = np.vstack([np.zeros((1, 256)), restored[:-1]])
                    prior_true[indices % meta["reset"] == 0] = 0
                    prior_decoded[indices % meta["reset"] == 0] = 0
                    teacher = float(np.sum((tiles-meta["alpha"]*prior_true)**2))
                    causal = float(np.sum((tiles-meta["alpha"]*prior_decoded)**2))
                    gaps.append(dict(matrix=item["id"], source=kind, seed=seed, codec=row["codec"],
                        alpha=meta["alpha"], teacher_forced_prediction_residual_energy=teacher,
                        reconstructed_context_residual_energy=causal, energy_gap=causal-teacher,
                        actual_codec_output_sse=row["sse"], original_energy=row["energy"],
                        scope="teacher-forced residual energy is an uncharged diagnostic oracle, not an encoded result or bitrate"))
        dump(target, dict(item=item, results=rows, teacher_forcing=gaps, status="PASS"))
        print(f"supplement {item['id']}: {len(rows)} rank-only streams, {len(gaps)} predictor gaps", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
