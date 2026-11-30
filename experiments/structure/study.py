"""Experiment 32: frozen panels, numerical gates, complete streams, and counterfactuals."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
import traceback

import numpy as np
import scipy
import torch

from experiments.manifests.weights import PROJECTIONS, Weights
from experiments.structure import codecs
from experiments.structure.decoder import decode, frame, ledger, pack_indices, unframe
from experiments.structure.diagnostics import diagnose
from experiments.structure.sources import (CONTROL_SEEDS, counterfactual, covariance_control,
                                            gf_support, synthetic, waterfill)
from experiments.synthesis.trellis_benchmark import evaluate


PRIOR = Path("results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen")
CHECKPOINTS = dict(smollm2=Path("data/smollm2-135m.safetensors"), llama2=Path("data/llama-2-7b-hf"))
CAPS = (1.10, 2.10, 3.10, 4.10)
CONTROLS = ("global", "within-row", "within-column", "common-rows-columns", "tiles", "signs",
            "iid-matched", "hetero-matched", "covariance-matched")
# Compression coverage frozen in manifest; all controls also receive full statistical diagnostics.
CODEC_CONTROLS = CONTROLS


def dump(path, value):
    def default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=default, allow_nan=False)+"\n")
    temporary.replace(path)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def clocks():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return dict(wall_monotonic=time.perf_counter(), cpu_seconds=ru.ru_utime+ru.ru_stime)


def maps():
    result = {"1mad": "1mad", "3inst-normalized": "3inst-normalized", "3inst-raw": "3inst-raw"}
    for stage in "abc":
        obj = json.loads((PRIOR/f"search-{stage}/selection.json").read_text())
        result[f"e28{stage}"] = obj["winners"][0]["program"]
    return result


def freeze(out):
    if (out/"manifest.json").exists():
        raise ValueError("already frozen: choose a new run directory")
    out.mkdir(parents=True, exist_ok=True)
    items, files, models = [], {}, {}
    panels = [("smollm2", "development", (0, 15, 29)),
              ("smollm2", "heldout-development", (5, 10, 20, 25)),
              ("smollm2", "exposed-stress", (11,)),
              ("llama2", "external-model-confirmation", (1, 16, 30))]
    for model, path in CHECKPOINTS.items():
        weights = Weights(path)
        shards = sorted({v[0] for v in weights.tensors.values()})
        for shard in shards:
            files[str(shard)] = dict(bytes=shard.stat().st_size, sha256=sha(shard))
        if model == "smollm2":
            revision = "d6a5589c239236d22370e2126bbe23d4843c47d9"
            evidence = "docs/archive/overview-2026-11-27.md; checkpoint sha checked against previous environment"
            expected = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"
            if files[str(path)]["sha256"] != expected:
                raise ValueError("SmolLM2 checksum differs from prior studies")
        else:
            metadata = path/".cache/huggingface/download/model-00001-of-00002.safetensors.metadata"
            revision = metadata.read_text().splitlines()[0]
            evidence = str(metadata)
            for shard in shards:
                cached = (path/f".cache/huggingface/download/{shard.name}.metadata").read_text().splitlines()
                if cached[0] != revision or cached[1] != files[str(shard)]["sha256"]:
                    raise ValueError("Llama local revision/hash metadata mismatch")
        models[model] = dict(path=str(path), revision=revision, revision_evidence=evidence,
                             actual_layers=weights.layers, tensor_count=len(weights.tensors))
        for panel_model, split, layers in panels:
            if model != panel_model:
                continue
            for layer in layers:
                for projection, group in PROJECTIONS.items():
                    if split == "exposed-stress" and projection != "down_proj":
                        continue
                    key = f"model.layers.{layer}.{group}.{projection}.weight"
                    if key not in weights.tensors:
                        raise ValueError(f"missing predeclared tensor {model}/{key}; no substitution")
                    shard, start, meta = weights.tensors[key]
                    rows, cols = meta["shape"]
                    # Fixed disjoint train/guard/test row bands. All observed widths >=512.
                    width, height = min(512, cols), min(128, rows-64)
                    width -= width % 16
                    height -= height % 16
                    if width < 16 or height < 16:
                        raise ValueError("panel requires an explicit amendment for this shape")
                    col = ((cols-width)//2)//16*16
                    test_start = rows-height
                    with shard.open("rb") as handle:
                        a, b = meta["data_offsets"]
                        handle.seek(start+a)
                        tensor_digest = hashlib.sha256()
                        remaining = b-a
                        while remaining:
                            block = handle.read(min(8*1024**2, remaining))
                            tensor_digest.update(block)
                            remaining -= len(block)
                    items.append(dict(id=f"{model}-l{layer:02d}-{projection.replace('_', '-')}", model=model,
                        layer=layer, projection=projection, split=split, tensor=key, shape=meta["shape"],
                        source_dtype=meta["dtype"], tensor_raw_sha256=tensor_digest.hexdigest(),
                        train=dict(rows=[0, 32], columns=[col, col+width]),
                        test=dict(rows=[test_start, rows], columns=[col, col+width]),
                        guard_rows=test_start-32, pilot_shape=[height, width],
                        previously_exposed="all public checkpoints; dev layers and layer11 have explicit prior exposure; other layers are new experiment confirmation, not blind research"))
    full = [i["id"] for i in items if (i["model"] == "smollm2" and
            ((i["layer"] == 0 and i["split"] == "development") or
             (i["projection"] == "down_proj" and i["split"] != "exposed-stress"))) or
            (i["model"] == "llama2" and i["projection"] == "down_proj")]
    dump(out/"manifest.json", dict(status="frozen-before-real-weight-scoring", utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv, source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_dirty=True, python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
        torch=torch.__version__, hip=torch.version.hip,
        gpu=str(torch.cuda.get_device_properties(0)) if torch.cuda.is_available() else None,
        models=models, files=files, matrices=items, frozen_maps=maps(),
        coordinate_order=dict(matrix="W[output row,input column]", scalar="r*columns+c",
                              trellis="consecutive 256 scalars of C-order flattening; may cross a row boundary",
                              transforms="bilateral 16x16 coordinate tiles; no matrix transpose or implicit padding",
                              prediction="previous reconstructed 256-scalar tile; resets every 1/4/16/64 tiles"),
        precision=dict(source="exact BF16/FP16 -> FP32 representation without value change", path_targets="normalized FP16",
                       decoded="FP16 for all operational codecs", scoring="FP64 against original values"),
        control_seeds=CONTROL_SEEDS, synthetic_seeds=list(range(320000, 320005)),
        diagnostic_controls=CONTROLS, compression_controls=CODEC_CONTROLS,
        pilot=dict(dev_matrices=21, region="last128 rows, centered512 columns (shape checked); first32 rows train, >=32 guard rows",
                   full_projection_ids=full, gpu_hour_cap=4, cpu_core_hour_cap=8,
                   count_shared_artifacts="standalone: full dictionary/basis/program included in every stream; no uncharged shared cost"),
        rates=dict(primary_cap=2.10, supporting_caps=CAPS, diagnostic_payload=[.5, 1, 2, 3, 4],
                   unsupported="0.5 payload trellis; d8/K65536 VQ deferred by bounded budget",
                   pairwise_match_tolerance=.02, structural_mixed_rate_target=2.08),
        primary_criterion=dict(family="FFN down_proj", relative_gain=.10, layers_at_least=3,
            required="positive relevant-shuffle interaction; direction consistent on heldout SmolLM2 and external Llama2; complete full-projection streams; matched rates <=0.02bpw"),
        scope=dict(experiment32="execute", experiment31="numerical reliability gate only; no new search campaign",
                   experiment33="not authorized by this request; conditional future work", experiment34="not part of this request"),
        source_sha256={str(p): sha(p) for p in sorted(Path("experiments/structure").glob("*.py"))}))
    print(f"frozen {len(items)} matrices, {len(full)} full projections", flush=True)


def record(out, context, name, payload, x, seconds):
    folder = out/"streams"/context["matrix"]
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{context['source']}-{context['seed']}-{name}"
    path = folder/f"{stem}.bin"
    path.write_bytes(payload)
    start = time.perf_counter()
    restored = decode(payload)
    decode_elapsed = time.perf_counter()-start
    metric = codecs.metrics(x, restored)
    arrays = {k: metric.pop(k) for k in ("row_nmse", "row_sse", "row_energy")}
    rows_folder = out/"rows"/context["matrix"]
    rows_folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rows_folder/f"{stem}.npz", **arrays)
    row = dict(**context, codec=name, **metric, **ledger(payload), encode_seconds=seconds,
               decode_seconds=decode_elapsed, decode_and_score_seconds=time.perf_counter()-start,
               decode_timing_version=2, input_shape=list(x.shape), elements=x.size,
               stream=str(path.relative_to(out)), sha256=sha(path), decoded_sha256=array_sha(restored),
               decoder_numeric_buffer_estimate_bytes=int(x.size*64+65536*4),
               decoder_memory_estimate="loose numeric-buffer estimate; interpreter memory separately measured by clean decoder process",
               encode_peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None)
    row["feasible_caps"] = [cap for cap in CAPS if row["total_bpw"] <= cap]
    return row


def fixtures(out):
    dest = out/"fixtures"
    dest.mkdir(exist_ok=True)
    if (dest/"gate.json").exists():
        if json.loads((dest/"gate.json").read_text())["status"] != "PASS":
            raise ValueError("fixture gate failed")
        return
    # Execute tests before any checkpoint values are loaded by this process.
    command = [sys.executable, "-m", "unittest", "tests.test_structure_compression", "tests.test_computational_synthesis", "-v"]
    run = subprocess.run(command, capture_output=True, text=True)
    (dest/"tests.log").write_text(run.stdout+run.stderr)
    if run.returncode:
        dump(dest/"gate-failure.json", dict(status="FAIL", command=command, returncode=run.returncode))
        raise RuntimeError("fixture tests failed; see fixtures/tests.log")
    manifest = json.loads((out/"manifest.json").read_text())
    mapping_specs = manifest["frozen_maps"]
    from experiments.structure.decoder import state_map
    gaussian_rows, quality = [], []
    for seed in manifest["synthetic_seeds"]:
        target = np.random.default_rng(seed).normal(size=(256, 256)).astype(np.float32)
        errors, elapsed, paths = evaluate(np.stack([state_map(spec) for spec in mapping_specs.values()]), target, 128, paths=True)
        for j, name in enumerate(mapping_specs):
            gaussian_rows.append(dict(seed=seed, codec=name, mse=float(errors[j].mean()), elapsed_s=elapsed,
                                      count=256, protocol="no source-adapted scale; FP16 path targets; original FP32 scores"))
        np.savez_compressed(dest/f"gaussian-{seed}.npz", targets=target, errors=errors, paths=paths)
    dump(dest/"gaussian.json", gaussian_rows)
    for name in ("iid", "hetero", "ar-0.0", "ar-0.5", "ar-0.9", "ar-0.99", "subspace-4", "subspace-8",
                 "subspace-4-noisy", "rank-2", "rank-4-noisy", "gf16", "tilecopy", "tilecopy-noisy", "tilecopy-random-layout"):
        for seed in manifest["synthetic_seeds"]:
            x, info = synthetic(name, seed)
            train, _ = synthetic(name, seed+10000)
            np.savez_compressed(dest/f"source-{name}-{seed}.npz", original=x)
            dump(dest/f"source-{name}-{seed}.json", info)
            context = dict(matrix=f"synthetic-{name}", source="original", seed=seed, split="synthetic", model="synthetic", layer=-1, projection=name)
            cases = {"trellis-1mad": lambda: codecs.trellis(x),
                     "scalar-global": lambda: codecs.scalar(x, group=x.size),
                     "scalar-group256": lambda: codecs.scalar(x),
                     "dct-trellis": lambda: codecs.trellis(x, geometry="dct16")}
            if name.startswith(("ar-", "subspace-")):
                basis, mean, eigen = codecs.fit_klt(train)
                cases["klt-allocated"] = lambda: codecs.klt(x, basis, mean, eigenvalues=eigen)
            if name.startswith("rank-"):
                rank = int(name.split("-")[1])
                cases["lowrank"] = lambda: codecs.lowrank(x, rank)
                if "factors_a" in info and not name.endswith("noisy"):
                    a, b = np.array(info["factors_a"], np.int8), np.array(info["factors_b"], np.int8)
                    cases["exact-factors"] = lambda: frame(dict(codec="int-factors", shape=list(x.shape), rank=rank), [a.tobytes(), b.tobytes()])
            if name == "gf16":
                symbols = (x+7.5).reshape(-1, 4).astype(np.int32)
                cases["gf-oracle"] = lambda: frame(dict(codec="gf16", shape=list(x.shape)), [pack_indices(symbols[:, :2], 4)])
                table = gf_support().astype(np.float32)-7.5
                cases["support-vq-oracle"] = lambda: codecs.vq(x, table=table)
                fitted, fitinfo = codecs.fit_vq(train, seed=seed, iterations=20, initializations=2)
                dump(dest/f"vq-training-{name}-{seed}.json", fitinfo)
                cases["trained-vq"] = lambda: codecs.vq(x, table=fitted)
            if name.startswith("tilecopy"):
                if name == "tilecopy":
                    symbols = (x.reshape(-1, 256)[::2]+7.5).astype(np.int32)
                    cases["copy-oracle"] = lambda: frame(dict(codec="tilecopy", shape=list(x.shape)), [pack_indices(symbols, 4)])
                cases["predict-reset4"] = lambda: codecs.predictive(x, 1., reset=4)
            for codec_name, function in cases.items():
                start = time.perf_counter()
                payload = function()
                quality.append(record(out, context, codec_name, payload, x, time.perf_counter()-start))
            if name.startswith("ar-"):
                rho = float(name[3:])
                covariance = rho**np.abs(np.arange(16)[:, None]-np.arange(16))
                dump(dest/f"waterfill-{name}.json", dict(covariance=covariance, eigenvalues=np.linalg.eigvalsh(covariance),
                    rates=[0, .5, 1, 2, 3, 4], ideal_mse=[waterfill(np.linalg.eigvalsh(covariance), r) for r in (0, .5, 1, 2, 3, 4)],
                    assumptions="known Gaussian covariance, asymptotic ensemble expected distortion; not empirical checkpoint bound"))
            print(f"fixture {name} seed{seed} complete", flush=True)
    dump(dest/"measurements.json", quality)
    gate = dict(status="PASS", tests="all structure and synthesis numerical tests passed on GPU", gaussian_mean={name: float(np.mean([r["mse"] for r in gaussian_rows if r["codec"] == name])) for name in mapping_specs},
                positive_controls={}, caveat="no independent generator author; source and decoder modules separate and known cases exhaustively verified")
    for name, challenger in (("hetero", "scalar-group256"), ("ar-0.9", "klt-allocated"), ("rank-2", "lowrank"), ("gf16", "gf-oracle"), ("tilecopy", "predict-reset4")):
        base = "scalar-global" if name == "hetero" else "trellis-1mad"
        gains = []
        for seed in manifest["synthetic_seeds"]:
            b = next(r for r in quality if r["projection"] == name and r["seed"] == seed and r["codec"] == base)
            c = next(r for r in quality if r["projection"] == name and r["seed"] == seed and r["codec"] == challenger)
            gains.append((b["nmse"]-c["nmse"])/b["nmse"])
        gate["positive_controls"][name] = dict(baseline=base, challenger=challenger, relative_gains=gains,
            passed=bool(min(gains) > .05), comparison="sensitivity gate; exact total rates in raw measurements; not all oracle baselines are rate-matched")
    if max(gate["gaussian_mean"][name] for name in ("1mad", "3inst-normalized", "e28a", "e28b", "e28c")) >= .071:
        gate["status"] = "FAIL"
    if not all(v["passed"] for v in gate["positive_controls"].values()):
        gate["status"] = "FAIL"
    dump(dest/"gate.json", gate)
    if gate["status"] != "PASS":
        raise RuntimeError("planted source power gate failed; affected real branches must stop")


def pilot_cases(x, train, mapping_specs, seed, full=False, selected=None):
    cases = {}
    if selected is None:
        for bits in (1, 2, 3, 4):
            for group in ((64, 128, 256, 512, x.size) if bits == 2 else (256,)):
                for learned, symmetric, label in ((False, False, "gaussian"), (True, False, "fitted"), (False, True, "symmetric")):
                    if bits != 2 and (learned or symmetric):
                        continue
                    name = f"scalar-{label}-b{bits}-g{group}"
                    cases[name] = lambda b=bits, g=group, l=learned, s=symmetric: codecs.scalar(x, b, g, l, s)
        for name, spec in mapping_specs.items():
            cases[f"trellis-{name}"] = lambda s=spec: codecs.trellis(x, s)
        for stride in (1, 3, 4):
            cases[f"trellis-1mad-k{stride}"] = lambda k=stride: codecs.trellis(x, stride=k)
        for geometry in ("dct16", "rht16"):
            cases[f"{geometry}-trellis"] = lambda g=geometry: codecs.trellis(x, geometry=g)
            cases[f"{geometry}-scalar"] = lambda g=geometry: codecs.scalar(x, geometry=g)
        table, fit_info = codecs.fit_vq(train, seed=seed)
        cases["vq-transfer"] = lambda: codecs.vq(x, table=table)
        cases["vq-adapted"] = lambda: codecs.vq(x, seed=seed)
        basis, mean, eigen = codecs.fit_klt(train)
        cases["klt-allocated"] = lambda: codecs.klt(x, basis, mean, eigenvalues=eigen)
        factors = codecs.lowrank_factors(x)
        for rank in (1, 2, 4, 8, 16, 32):
            cases[f"lowrank-r{rank}"] = lambda r=rank: codecs.lowrank(x, r, factors=factors)
        alpha = codecs.fit_predictor(train)
        for reset in (1, 4, 16, 64):
            cases[f"predict-reset{reset}"] = lambda r=reset: codecs.predictive(x, alpha, r)
    else:
        for name in selected["local_codecs"]:
            if name.startswith("trellis-"):
                spec = mapping_specs[name.removeprefix("trellis-")]
                cases[name] = lambda s=spec: codecs.trellis(x, s)
            elif name == "vq-adapted":
                cases[name] = lambda: codecs.vq(x, seed=seed)
            elif name.startswith("scalar-"):
                parts = name.split("-")
                learned, symmetric = parts[1] == "fitted", parts[1] == "symmetric"
                bits, group = int(parts[2][1:]), int(parts[3][1:])
                cases[name] = lambda b=bits, g=group, l=learned, s=symmetric: codecs.scalar(x, b, g, l, s)
            else:
                raise ValueError(name)
        for name in selected["structural_codecs"]:
            if name.endswith("-trellis"):
                cases[name] = lambda g=name.removesuffix("-trellis"): codecs.trellis(x, geometry=g)
            elif name == "klt-allocated":
                basis, mean, eigen = codecs.fit_klt(train)
                cases[name] = lambda: codecs.klt(x, basis, mean, eigenvalues=eigen)
            elif name.startswith("lowrank-r"):
                rank = int(name.removeprefix("lowrank-r"))
                cases[name] = lambda r=rank: codecs.lowrank(x, r)
            elif name.startswith("predict-reset"):
                reset = int(name.removeprefix("predict-reset"))
                alpha = codecs.fit_predictor(train)
                cases[name] = lambda a=alpha, r=reset: codecs.predictive(x, a, r)
            else:
                raise ValueError(name)
    return cases


def panel(out, confirmation=False):
    manifest = json.loads((out/"manifest.json").read_text())
    if json.loads((out/"fixtures/gate.json").read_text())["status"] != "PASS":
        raise RuntimeError("real-data gate closed")
    selected = json.loads((out/"selection.json").read_text()) if confirmation else None
    splits = ("heldout-development", "external-model-confirmation", "exposed-stress") if confirmation else ("development",)
    entries = [item for item in manifest["matrices"] if item["split"] in splits]
    readers = {model: Weights(path) for model, path in CHECKPOINTS.items()}
    start_clocks = clocks()
    phase = "confirmation" if confirmation else "pilot"
    folder = out/phase
    folder.mkdir(exist_ok=True)
    for item in entries:
        path = folder/f"{item['id']}.json"
        if path.exists():
            continue
        weights = readers[item["model"]].get(item["layer"], item["projection"])
        tr, te = item["train"], item["test"]
        train = weights[slice(*tr["rows"]), slice(*tr["columns"])].copy()
        x = weights[slice(*te["rows"]), slice(*te["columns"])].copy()
        inputs = folder/"inputs"
        inputs.mkdir(exist_ok=True)
        # Exact source values stored as original 16-bit checkpoint representations.
        raw = (x.view(np.uint32) >> 16).astype(np.uint16) if item["source_dtype"] == "BF16" else x.astype(np.float16).view(np.uint16)
        np.savez_compressed(inputs/f"{item['id']}.npz", original_raw16=raw, train=train)
        results, diagnostics, failures = [], {}, []
        sources = [("original", 0)] + [(kind, seed) for kind in CONTROLS for seed in CONTROL_SEEDS]
        for kind, seed in sources:
            y, info = (covariance_control(train, x.shape, seed) if kind == "covariance-matched" else counterfactual(x, kind, seed))
            arrays = {k: value for k, value in info.items() if isinstance(value, np.ndarray)}
            masks = folder/"controls"/item["id"]
            masks.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(masks/f"{kind}-{seed}.npz", **arrays)
            diagnostics[f"{kind}-{seed}"] = dict(source_metadata={k: v for k, v in info.items() if k not in arrays},
                input_sha256=array_sha(y), diagnostic=diagnose(y, train))
            if kind != "original" and kind not in CODEC_CONTROLS:
                continue
            # Prediction/table/basis fitted on matching transformed *disjoint* train band.
            if kind == "original":
                matched_train = train
            elif kind == "covariance-matched":
                matched_train, _ = covariance_control(train, train.shape, seed+100000)
            else:
                train_seed = seed if kind == "common-rows-columns" else seed+100000
                matched_train, _ = counterfactual(train, kind, train_seed)
            context = dict(matrix=item["id"], source=kind, seed=seed, split=item["split"],
                           model=item["model"], layer=item["layer"], projection=item["projection"], coverage="region")
            preparation_start = time.perf_counter()
            candidates = pilot_cases(y, matched_train, manifest["frozen_maps"], 320400+seed, selected=selected)
            preparation_seconds = time.perf_counter()-preparation_start
            for name, function in candidates.items():
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                begin = time.perf_counter()
                payload = function()
                result = record(out, context, name, payload, y, time.perf_counter()-begin)
                result["adaptation"] = "disjoint-region transfer plus charged target scales" if name in ("vq-transfer", "klt-allocated") or name.startswith("predict-") else "matrix-adapted; all fitted decoder parameters serialized"
                result["source_shared_preparation_seconds"] = preparation_seconds
                result["encode_seconds_excludes_shared_preparation"] = True
                results.append(result)
            print(f"{phase} {item['id']} {kind} seed{seed}: {len(candidates)} complete streams", flush=True)
            elapsed = time.perf_counter()-start_clocks["wall_monotonic"]
            cpu = clocks()["cpu_seconds"]-start_clocks["cpu_seconds"]
            if not confirmation and (elapsed > 4*3600 or cpu > 8*3600):
                dump(folder/f"{item['id']}-partial.json", dict(results=results, diagnostics=diagnostics, status="TIMEOUT"))
                raise RuntimeError("predeclared pilot budget reached; not evidence of incompressibility")
        dump(path, dict(item=item, results=results, diagnostics=diagnostics, failures=failures, status="PASS"))
    finish = clocks()
    dump(folder/"runtime.json", dict(wall_seconds=finish["wall_monotonic"]-start_clocks["wall_monotonic"],
                                    cpu_seconds=finish["cpu_seconds"]-start_clocks["cpu_seconds"],
                                    note="phase wall-time is conservative upper bound on occupied GPU time; CPU time process accounting"))


def select(out):
    from experiments.structure.timing_metadata import normalize
    normalize(out)
    if (out/"selection.json").exists():
        raise ValueError("selection already frozen")
    manifest = json.loads((out/"manifest.json").read_text())
    expected = {r["id"] for r in manifest["matrices"] if r["split"] == "development"}
    completed = {json.loads(path.read_text())["item"]["id"] for path in (out/"pilot").glob("*-l*.json")
                 if json.loads(path.read_text()).get("status") == "PASS"}
    if completed != expected:
        raise RuntimeError(f"cannot freeze selection: missing development matrices {sorted(expected-completed)}")
    rows = []
    for path in sorted((out/"pilot").glob("*-l*.json")):
        rows.extend(json.loads(path.read_text())["results"])
    originals = [r for r in rows if r["source"] == "original" and r["total_bpw"] <= 2.10]
    local = lambda name: name.startswith(("scalar-", "trellis-", "vq-"))
    baseline = {}
    for row in originals:
        if local(row["codec"]):
            old = baseline.get(row["matrix"])
            if old is None or row["nmse"] < old["nmse"]:
                baseline[row["matrix"]] = row
    scores = {}
    down = [r for r in originals if r["projection"] == "down_proj"]
    for row in down:
        if not local(row["codec"]):
            scores.setdefault(row["codec"], []).append((baseline[row["matrix"]]["nmse"]-row["nmse"])/baseline[row["matrix"]]["nmse"])
    ordered = sorted(scores, key=lambda name: -np.median(scores[name]))
    # Freeze a representative of each mechanism; not a best-example matrix selection.
    structural = []
    for prefix in ("lowrank-", "predict-", "dct16-", "rht16-", "klt-"):
        candidates = [name for name in ordered if name.startswith(prefix)]
        if candidates:
            chosen = candidates[0]
            if prefix == "predict-" and "predict-reset1" in candidates:
                # A <=0.1% relative-distortion selection tie does not justify a longer serial chain.
                if np.median(scores[chosen])-np.median(scores["predict-reset1"]) <= .001:
                    chosen = "predict-reset1"
            structural.append(chosen)
    scalar_scores = {}
    for row in originals:
        if row["codec"].startswith("scalar-"):
            scalar_scores.setdefault(row["codec"], []).append(row["nmse"])
    scalar_name = min(scalar_scores, key=lambda name: np.median(scalar_scores[name]))
    chosen = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), criterion="median development down_proj gain at cap2.10; mechanism representative frozen once",
        local_codecs=["trellis-1mad", "trellis-3inst-normalized", "trellis-3inst-raw", "trellis-e28a", "trellis-e28b", "trellis-e28c", scalar_name, "vq-adapted"],
        structural_codecs=structural, scores={name: dict(gains=values, median=float(np.median(values))) for name, values in scores.items()},
        matrices=len(baseline), pilot_sha256={str(p.relative_to(out)): sha(p) for p in (out/"pilot").glob("*-l*.json")},
        predictor_selection_tie_rule="prefer reset1 when within0.001 relative improvement of best development reset; fixed before confirmation",
        continuation="all predeclared confirmation regions plus bounded full-projection panel; confirm negative directions too; no new E synthesis")
    dump(out/"selection.json", chosen)
    print(json.dumps(chosen, indent=2), flush=True)


def full_panel(out):
    start_clocks = clocks()
    manifest = json.loads((out/"manifest.json").read_text())
    selected = json.loads((out/"selection.json").read_text())
    # Frozen local suite plus two best structural families from dev down-proj. Other families region-only.
    ordered = sorted(selected["structural_codecs"], key=lambda name: -selected["scores"][name]["median"])
    full_selection = dict(selected, structural_codecs=ordered[:2])
    dump(out/"full-projection-codecs.json", dict(**full_selection, decision_before_full_confirmation=True,
        controls="original and three global shuffles for all down projections; other full-matrix projection types original only"))
    readers = {model: Weights(path) for model, path in CHECKPOINTS.items()}
    folder = out/"full"
    folder.mkdir(exist_ok=True)
    for item in manifest["matrices"]:
        if item["id"] not in manifest["pilot"]["full_projection_ids"]:
            continue
        path = folder/f"{item['id']}.json"
        if path.exists():
            continue
        x = readers[item["model"]].get(item["layer"], item["projection"])
        # Full-matrix adaptation is explicit; basis/table trained on target charged in stream.
        sources = [("original", 0)] + ([("global", seed) for seed in CONTROL_SEEDS] if item["projection"] == "down_proj" else [])
        results = []
        for kind, seed in sources:
            y, control_info = counterfactual(x, kind, seed)
            if kind != "original":
                dump(folder/"control-recipes"/item["id"]/f"{kind}-{seed}.json", dict(
                    seed=seed, kind=kind, shape=list(x.shape), numpy=np.__version__,
                    generator="np.random.default_rng(seed).permutation(elements); inverse=argsort(indices)",
                    representation="lossless deterministic generator specification instead of expanded arrays",
                    indices_sha256=array_sha(control_info["indices"]), inverse_sha256=array_sha(control_info["inverse"]),
                    source_energy_fp64=float(np.sum(x.astype(np.float64)**2)),
                    control_energy_fp64=float(np.sum(y.astype(np.float64)**2))))
            context = dict(matrix=item["id"], source=kind, seed=seed, split=item["split"], model=item["model"],
                           layer=item["layer"], projection=item["projection"], coverage="full")
            cases = pilot_cases(y, y, manifest["frozen_maps"], 320400+seed, full=True, selected=full_selection)
            checkpoint = folder/"checkpoints"/f"{item['id']}-{kind}-{seed}.json"
            cached = {}
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_text())
                if saved["selection_sha256"] != sha(out/"selection.json"):
                    raise ValueError("full checkpoint belongs to another frozen selection")
                cached = {row["codec"]: row for row in saved["results"]}
            for name, function in cases.items():
                if name in cached:
                    results.append(cached[name])
                    continue
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                begin = time.perf_counter()
                payload = function()
                # Separate namespace for full projections to avoid overwriting region streams.
                full_context = dict(context, matrix=item["id"]+"-full")
                row = record(out, full_context, name, payload, y, time.perf_counter()-begin)
                row["matrix"] = item["id"]
                row["adaptation"] = "matrix-adapted; complete parameter/stream costs charged"
                results.append(row)
                cached[name] = row
                dump(checkpoint, dict(status="complete" if len(cached) == len(cases) else "in-progress",
                    selection_sha256=sha(out/"selection.json"), item=item, source=kind, seed=seed,
                    results=list(cached.values())))
                print(f"full {item['id']} {kind} {seed} {name}: {row['nmse']:.6f} at {row['total_bpw']:.5f}bpw ({row['encode_seconds']:.1f}s)", flush=True)
            del y
        dump(path, dict(item=item, results=results, status="PASS", geometry="entire original projection; no sampled extrapolation"))
    finish = clocks()
    dump(folder/"runtime.json", dict(wall_seconds=finish["wall_monotonic"]-start_clocks["wall_monotonic"],
                                    cpu_seconds=finish["cpu_seconds"]-start_clocks["cpu_seconds"],
                                    note="wall-time is an upper bound on occupied GPU time; no inference timing claim"))


def clean_verify(out):
    rows = []
    for phase in ("pilot", "confirmation", "full", "supplement"):
        for path in (out/phase).glob("*-l*.json"):
            rows.extend(json.loads(path.read_text())["results"])
    rows.extend(json.loads((out/"fixtures/measurements.json").read_text()))
    extra = out/"fixtures/counterfactuals/measurements.json"
    if extra.exists():
        rows.extend(json.loads(extra.read_text()))
    scale_audit = out/"audits/scale-grid/measurements.json"
    if scale_audit.exists():
        rows.extend(json.loads(scale_audit.read_text()))
    jobs = [{"stream": str((out/r["stream"]).resolve()), "sha256": r["decoded_sha256"], "payload_sha256": r["sha256"]} for r in rows]
    dump(out/"decoder-jobs.json", jobs)
    with (out/"decoder-process.log").open("w") as log:
        process = subprocess.run([sys.executable, "-m", "experiments.structure.verify", str(out/"decoder-jobs.json")],
                                 stdout=log, stderr=subprocess.STDOUT, text=True)
    if process.returncode:
        raise RuntimeError("clean decoder parity failed")
    dump(out/"decoder-verification.json", dict(status="PASS", streams=len(jobs), input_access="no original weights or encoder modules; audited process forbids checkpoint/source arrays",
         log_sha256=sha(out/"decoder-process.log")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["freeze", "fixtures", "pilot", "select", "confirmation", "full", "verify"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available() and args.stage not in ("select", "verify"):
        raise RuntimeError("run outside workspace sandbox with MI300X visible")
    operations = dict(freeze=freeze, fixtures=fixtures, pilot=panel, select=select,
                      confirmation=lambda p: panel(p, confirmation=True), full=full_panel, verify=clean_verify)
    try:
        operations[args.stage](args.out)
    except Exception:
        dest = args.out/"failures"
        dest.mkdir(parents=True, exist_ok=True)
        (dest/f"{args.stage}-{time.time_ns()}.log").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
