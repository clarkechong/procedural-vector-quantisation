"""Clarify early timing fields; never treat scoring time as decoder latency."""

from pathlib import Path
import json

from experiments.structure.study import dump


def normalize(out):
    changed = 0
    paths = [path for phase in ("pilot", "confirmation", "full", "supplement") for path in (out/phase).glob("*-l*.json")]
    paths += [out/"fixtures/measurements.json", out/"fixtures/counterfactuals/measurements.json"]
    for path in paths:
        if not path.exists():
            continue
        obj = json.loads(path.read_text())
        rows = obj if isinstance(obj, list) else obj["results"]
        dirty = False
        for row in rows:
            if row.get("decode_timing_version") not in (1, 2):
                row["decode_and_score_seconds"] = row.pop("decode_seconds", None)
                row["decode_seconds"] = None
                row["decode_timing_version"] = 1
                row["decode_timing_scope"] = "early combined decode, FP64 scoring, and row-artifact timing; pure decoder latency not measured"
                changed += 1
                dirty = True
        if dirty:
            dump(path, obj)
    return changed
