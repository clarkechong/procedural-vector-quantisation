"""Frozen IID-Gaussian benchmark; reuses the validated QTIP batched encoder."""

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.reference.qtip.batched_trellis import quantize
from experiments.reference.qtip.tailbite import quantize as cpu_quantize, pack_path, unpack_path
from experiments.synthesis.computational import Op, Program, byte_mad, execute, references


PIN = "e90c6688c8dfae326a3a81b5eb032db7c6680ec0"
SEEDS = dict(reference=20261127, short=270281, selection=270282, holdout=270283,
             search_a=280100, search_b=280200, search_c=280300, audit=290001)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(out, args, status, **extra):
    out = Path(out)
    sources = [p for p in Path("experiments/synthesis").glob("*.py")]
    sources += [Path("experiments/reference/qtip/batched_trellis.py")]
    sources += [Path("experiments/hardware/computational_frontier.py")]
    write_json(out / "manifest.json", dict(
        status=status, recorded_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv, arguments=vars(args),
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
        source_sha256={str(p): sha(p) for p in sources},
        python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
        gpu=str(torch.cuda.get_device_properties(0)) if torch.cuda.is_available() else None,
        upstream_commit=PIN, seeds=SEEDS,
        benchmark=dict(distribution="IID standard Gaussian", length=256, state_bits=16, stride=2,
                       payload_bits=512, boundary="QTIP two-pass midpoint tail-biting",
                       input_cast="FP16 before FP32 path costs", scoring="MSE against original FP32 input",
                       vector_scale="none"),
        artifact_sha256={str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
                         if p.is_file() and p.name != "manifest.json"}, **extra))


def gaussian(split, count, length=256):
    return np.random.default_rng(SEEDS[split]).standard_normal((count, length)).astype(np.float32)


@torch.no_grad()
def evaluate(maps, targets, max_batch=64, paths=False):
    """Each candidate sees identical targets. Rowwise maps change no transitions."""
    maps = np.asarray(maps, dtype=np.float32)
    if maps.ndim == 1:
        maps = maps[None]
    if not np.isfinite(maps).all():
        raise ValueError("nonfinite computational map")
    count, reps = len(maps), len(targets)
    errors = np.empty((count, reps), dtype=np.float64)
    saved = []
    mapping = torch.from_numpy(maps).to("cuda")
    data = torch.from_numpy(np.asarray(targets, dtype=np.float32)).to("cuda")
    start = time.perf_counter()
    for offset in range(0, count * reps, max_batch):
        ids = torch.arange(offset, min(offset + max_batch, count * reps), device="cuda")
        m = mapping[ids // reps]
        target = data[ids % reps]
        decoded, path = quantize(target, m)
        err = ((decoded - target).double().square().mean(1)).cpu().numpy()
        errors.reshape(-1)[offset:offset+len(err)] = err
        if paths:
            saved.extend(path.cpu().numpy())
    torch.cuda.synchronize()
    return errors, time.perf_counter() - start, np.asarray(saved) if paths else None


def summarize(values):
    v = np.asarray(values, dtype=np.float64)
    half = float(1.96 * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None
    return dict(mse=float(v.mean()), ci95_halfwidth=half, vectors=len(v))


def planted():
    """Template enumeration with inferred literals; no reference constants in search."""
    states = np.arange(65536, dtype=np.uint32)
    probe = np.array([0, 1, 2, 7, 19, 63, 129, 511, 4097, 32769, 65535], dtype=np.uint32)
    targets = {
        "arithmetic": Program((Op("MAD", ("s", 7, 13)), Op("UTOF", ("r0",))), "planted-arithmetic"),
        "boolean": Program((Op("ROTL", ("s", 7)), Op("XOR", ("r0", 0xa5c3)),
                            Op("UTOF", ("r1",))), "planted-boolean"),
        "mul120": Program((Op("MUL", ("s", 120)), Op("I8TOF", ("r0",))), "planted-mul120"),
    }
    result = {}
    for name, target in targets.items():
        outputs = execute(target, probe)
        candidates = []
        if name == "arithmetic":
            # Fit literals from examples for each one-operation affine template.
            b, a = int(outputs[0]), int(outputs[1] - outputs[0])
            candidates += [Program((Op("ADD", ("s", b)), Op("UTOF", ("r0",)))),
                           Program((Op("MUL", ("s", a)), Op("UTOF", ("r0",)))),
                           Program((Op("MAD", ("s", a, b)), Op("UTOF", ("r0",))))]
        elif name == "boolean":
            for code in ("SHL", "SHR", "ROTL"):
                for shift in range(32):
                    candidates.append(Program((Op(code, ("s", shift)),
                        Op("XOR", ("r0", int(outputs[0]))), Op("UTOF", ("r1",)))))
        else:
            for a in range(256):
                candidates.append(Program((Op("MUL", ("s", a)), Op("I8TOF", ("r0",)))))
        matches = [c.validate() for c in candidates if np.array_equal(execute(c, probe), outputs)]
        exact = [c for c in matches if np.array_equal(execute(c, states), execute(target, states))]
        if not exact:
            raise AssertionError(f"planted recovery failed: {name}")
        result[name] = dict(passed=True, enumerated=len(candidates), example_matches=len(matches),
                            exact_matches=len(exact), domain_states=65536,
                            method="template enumeration and example-derived literal fitting",
                            planted=target.to_dict(), recovered=exact[0].to_dict())
    return result


def validate(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest(out, args, "running")
    source = args.qtip_source / "lib/codebook/bitshift.py"
    actual = subprocess.check_output(["git", "-C", str(args.qtip_source), "rev-parse", "HEAD"], text=True).strip()
    if actual != PIN:
        raise ValueError("QTIP source is not at the pinned revision")
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and
                 node.name in ("decode_1mad", "decode_3inst")]
    scope = dict(np=np, torch=torch)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), scope)
    states = np.arange(65536, dtype=np.uint32)
    refs = references()
    parity = {}
    for label, function in (("qtip-1mad", "decode_1mad"), ("qtip-3inst", "decode_3inst")):
        expected = scope[function](torch.from_numpy(states.astype(np.int64))).numpy()
        observed = execute(refs[label], states)
        np.testing.assert_array_equal(observed, expected)
        parity[label] = dict(equal_states=65536, output_sha256=hashlib.sha256(observed.tobytes()).hexdigest(),
                             grammar_ops=len(refs[label].ops), program=refs[label].to_dict())
    write_json(out / "grammar-validation.json", dict(upstream_source_sha256=sha(source), parity=parity,
                                                     recovery=planted()))
    print("all-state upstream parity and planted recovery passed", flush=True)
    target = gaussian("reference", 256)
    raw3 = execute(refs["qtip-3inst"], states)
    rms3 = float(np.sqrt(np.mean(raw3.astype(np.float64)**2)))
    p3 = refs["qtip-3inst"]
    refs["qtip-3inst"] = Program((*p3.ops, Op("FDIV", ("r4", rms3))), "qtip-3inst-normalized")
    names = ["qtip-1mad", "qtip-3inst-normalized", "mul120", "qtip-3inst-raw", "random-gaussian"]
    maps = np.stack([execute(p, states) for p in refs.values()] + [raw3] +
                    [np.random.default_rng(270270).standard_normal(65536).astype(np.float32)])
    errors, seconds, paths = evaluate(maps, target, args.batch, paths=True)
    rows, summary = [], {}
    for i, name in enumerate(names):
        summary[name] = summarize(errors[i])
        for j, mse in enumerate(errors[i]):
            rows.append(dict(method=name, vector=j, mse=mse))
        print(name, summary[name], flush=True)
        for j in range(2):
            decoded, reference_path = cpu_quantize(target[j], maps[i])
            np.testing.assert_array_equal(paths[i*len(target)+j], reference_path)
            payload = pack_path(reference_path)
            if len(payload) != 64:
                raise AssertionError("payload is not exactly 512 bits")
            np.testing.assert_array_equal(unpack_path(payload, 256), reference_path)
    # Isolated insertion test: random constants never reused by independent search.
    rng = np.random.default_rng(2702701)
    bad = [byte_mad(int(rng.integers(0, 65536)), int(rng.integers(0, 65536))) for _ in range(16)]
    candidates = [*bad, refs["qtip-1mad"], refs["qtip-3inst"]]
    insertion, insertion_time, _ = evaluate(np.stack([execute(p, states) for p in candidates]),
                                            gaussian("selection", 16), args.batch)
    ranks = np.argsort(np.argsort(insertion.mean(1))) + 1
    if max(ranks[-2:]) > 4:
        raise AssertionError("known references not recognized")
    write_json(out / "reference-summary.json", dict(summary=summary, elapsed_s=seconds,
        exact_cpu_path_checks=10, packed_roundtrip_checks=10, payload_bytes_per_vector=64,
        qtip_3inst_global_rms=rms3,
        inserted_qtip_ranks=ranks[-2:].tolist(), inserted_population=len(candidates),
        inserted_mse=insertion.mean(1).tolist(), insertion_elapsed_s=insertion_time,
        fixed_threshold=0.070, achieved=bool(max(errors[:2].mean(1)) < 0.070)))
    write_csv(out / "reference-vectors.csv", rows)
    np.savez_compressed(out / "reference-paths.npz", paths=paths, targets=target, mappings=maps)
    manifest(out, args, "complete", elapsed_s=seconds + insertion_time)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--qtip-source", type=Path, default=Path("/tmp/qtip-official"))
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    validate(args)


if __name__ == "__main__":
    main()
