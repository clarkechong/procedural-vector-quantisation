"""Original-domain round trips and marginal/local statistics of fixed geometries."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.structure.analyze import csv_write
from experiments.structure.decoder import transform
from experiments.structure.diagnostics import correlation
from experiments.structure.sources import counterfactual, covariance_control
from experiments.structure.study import array_sha, dump


def run(out):
    dest = out/"geometry-audit"
    dest.mkdir(exist_ok=True)
    for phase in ("pilot", "confirmation"):
        for path in sorted((out/phase).glob("*-l*.json")):
            obj = json.loads(path.read_text())
            item = obj["item"]
            result = dest/f"{item['id']}.json"
            if result.exists():
                continue
            saved = np.load(out/phase/"inputs"/f"{item['id']}.npz")
            raw, train = saved["original_raw16"], saved["train"]
            original = ((raw.astype(np.uint32) << 16).view(np.float32) if item["source_dtype"] == "BF16"
                        else raw.view(np.float16).astype(np.float32))
            rows = []
            for label in obj["diagnostics"]:
                kind, seed = label.rsplit("-", 1)
                seed = int(seed)
                x = (covariance_control(train, original.shape, seed)[0] if kind == "covariance-matched"
                     else counterfactual(original, kind, seed)[0])
                if array_sha(x) != obj["diagnostics"][label]["input_sha256"]:
                    raise AssertionError("geometry audit source mismatch")
                energy = float(np.sum(x.astype(np.float64)**2))
                for geometry in ("native", "dct16", "rht16"):
                    y = transform(x, geometry)
                    inverse = transform(y, geometry, inverse=True)
                    relative = float(np.sum(y.astype(np.float64)**2)/energy-1)
                    reconstruction = float(np.sum((inverse.astype(np.float64)-x)**2)/energy)
                    if abs(relative) > 2e-6 or reconstruction > 3e-12:
                        raise AssertionError("fixed geometry fails energy/inverse check")
                    centered = y.astype(np.float64)-np.mean(y, dtype=np.float64)
                    variance = float(np.mean(centered**2))
                    rows.append(dict(matrix=item["id"], model=item["model"], layer=item["layer"], projection=item["projection"],
                        split=item["split"], source=kind, seed=seed, geometry=geometry,
                        forward_fp32_relative_energy_change=relative, inverse_fp32_nmse=reconstruction,
                        excess_kurtosis=float(np.mean(centered**4)/variance**2-3),
                        row_lag1=correlation(y[:-1], y[1:])["centered_correlation"],
                        column_lag1=correlation(y[:, :-1], y[:, 1:])["centered_correlation"]))
            dump(result, dict(status="PASS", results=rows))
    rows = []
    for path in dest.glob("*-l*.json"):
        rows.extend(json.loads(path.read_text())["results"])
    csv_write(dest/"measurements.csv", rows)
    dump(dest/"status.json", dict(status="PASS", matrices=len({r["matrix"] for r in rows}), checks=len(rows),
         maximum_abs_relative_energy_error=max(abs(r["forward_fp32_relative_energy_change"]) for r in rows),
         maximum_inverse_nmse=max(r["inverse_fp32_nmse"] for r in rows),
         scope="fixed known transforms; FP32 rounding measured; marginal statistics are diagnostics, not rate bounds"))
    print(f"PASS geometry checks on {len(rows)} matrix/source/geometry cases", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
