"""Fresh run provenance, immutable input audit and complete stream measurements."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np
import torch

from experiments.manifests.weights import Weights
from experiments.structure.study import array_sha, dump, sha
from experiments.structure.decoder import unframe
from experiments.structure import codecs as old
from experiments.global_rate.decoder import decode,byte_ledger
from experiments.global_rate.codecs import SCALES


OLD = Path("results/e32-structure-compressibility/mi300x-20261129")
CHECKPOINTS = dict(smollm2=Path("data/smollm2-135m.safetensors"), llama2=Path("data/llama-2-7b-hf"))
SEEDS = (323101, 323102, 323103)
OUT = Path("results/e32g-35/20261129-mi300x")


def load(model, layer, projection="down_proj"):
    return Weights(CHECKPOINTS[model]).get(layer, projection)


def item(model, layer, projection="down_proj", split="development"):
    return dict(id=f"{model}-l{layer:02d}-{projection.replace('_', '-')}", model=model,
                layer=layer, projection=projection, split=split)


def freeze(out):
    target = out/"frozen-manifest.json"
    if target.exists():
        raise ValueError("run already frozen")
    prior = json.loads((OLD/"manifest.json").read_text())
    checked = 0
    for name, expected in prior["artifact_sha256"].items():
        if sha(OLD/name) != expected:
            raise ValueError(f"frozen E32 artifact changed: {name}")
        checked += 1
    completion = json.loads((OLD/"completion.json").read_text())
    for name, expected in completion["source_sha256"].items():
        if sha(name) != expected:
            raise ValueError(f"E32 source dependency changed: {name}")
    for name, expected in prior["files"].items():
        if sha(name) != expected["sha256"]:
            raise ValueError(f"checkpoint changed: {name}")
    development = [item("smollm2", l) for l in (0, 15, 29)]+[item("llama2", 1)]
    confirmation = [item("smollm2", l, split="locked-confirmation") for l in (5, 10, 20, 25)]
    confirmation += [item("llama2", l, split="locked-confirmation") for l in (16, 30, 8)]
    attention = [item("smollm2", l, "o_proj", "development" if l == 0 else "locked-full-projection-confirmation") for l in (0, 5, 10, 20, 25)]
    attention += [item("smollm2", 5, p, "projection-control") for p in ("q_proj", "down_proj")]
    panels = development+confirmation+attention
    for row in panels:
        x = load(row["model"], row["layer"], row["projection"])
        row.update(shape=list(x.shape), source_fp32_sha256=array_sha(x), source_dtype="BF16" if row["model"] == "smollm2" else "F16",
                   cap_bytes={str(c):int(np.floor(c*x.size/8)) for c in (.60, 1.10, 2.10, 3.10)},
                   prior_exposure="E32 full down / regional o,q; exposed checkpoint; no blind claim" if row["layer"] != 8 else "unused full projection; exposed checkpoint")
    sources = {str(p):sha(p) for p in sorted(Path("experiments").rglob("*.py"))}
    dump(target, dict(status="frozen-before-real-scoring", utc=datetime.now(timezone.utc).isoformat(),
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(), dirty=True,
        old_manifest_sha256=sha(OLD/"manifest.json"), old_completion_sha256=sha(OLD/"completion.json"),
        verified_old_artifacts=checked, old_primary_status=completion["primary_decision"]["status"],
        models=prior["models"], checkpoint_files=prior["files"], frozen_maps=prior["frozen_maps"],
        development=development, confirmation=confirmation, attention=attention, seeds=SEEDS,
        scales=list(SCALES), scale_policy="20 choices: 17 log-spaced .5..4 plus .9,1,1.1; endpoint audit widens development only then freezes; equal all-method budget",
        local_maps=["1mad", "3inst-raw", "3inst-normalized", "e28b"],
        caps=[.60, 1.10, 2.10, 3.10], maximum_rank=256,
        global_candidates="all feasible ranks0,4,8,16,32,64,128,256 x fp16/int8/int4: rank-only diagnostics; six low/high-rank residual candidates, three prioritized/audit slots, one correction-first two-iteration candidate: at most12 residual encodes per matrix",
        global_gate=dict(primary_median_gain=.10, pilot_stop_below=.05, positive_shuffle_interaction=True, majority_positive=True, rate_gap=.02),
        pilot_budget=dict(global_rate_gpu_seconds=14400, global_rate_cpu_core_seconds=28800, attention_gpu_seconds=3600, hardware_ab_seconds=7200, hardware_c_seconds=10800, search_seconds=3600),
        controls="three fixed global seeds on shortlisted global configs; common row/column permutation and moment Gaussian on development subset; planted full large shape before interpreting null",
        rate_allocation="exact optimum within adjacent encoded-mode pairs by sorting equal32byte increments, not unrestricted global optimum; real mode byte+scale2bytes per256weights; no fake padding/interpolation",
        half_bit="zero/one real mixed mode control; V2 optional NOT RUN unless separately implemented/verified",
        tolerances=dict(svd_energy_relative=.005, factor_tail_slack=1e-7, direct_trace_rtol=2e-11, kernel_abs=.02, kernel_rel=.005),
        source_sha256=sources, python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, hip=torch.version.hip,
        conditional=dict(e33="requires new specific replicated dependency evidence; not automatic", e35="small Smol calibration allowed; full Llama conditional", e34d="requires >=10% cheap-map headroom at two tuned configurations + ISA/resources")))
    print("FROZEN", target, "prior artifacts", checked, flush=True)


def record(out, context, name, payload, x, seconds=None, **extra):
    stem = f"{context['id']}-{context.get('source', 'original')}-{context.get('seed', 0)}-{name}"
    dest = out/"streams"/(stem+".bin")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(payload)
    decoded = decode(payload)
    stats = old.metrics(x, decoded)
    rows = {k:stats.pop(k) for k in ("row_nmse", "row_sse", "row_energy")}
    rowfile = out/"rd/rows"/(stem+".npz")
    rowfile.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(rowfile, **rows)
    meta, chunks, header = unframe(payload)
    entry = dict(**context, method=name, stream=str(dest.relative_to(out)), total_bytes=len(payload), total_bpw=8*len(payload)/x.size,
                 bytes_by_field=dict(header=header, **{f"section{i}":len(c) for i, c in enumerate(chunks)}),
                 recursive_byte_ledger=byte_ledger(payload),
                 source_sha256=array_sha(np.asarray(x,dtype=np.float32)), payload_sha256=sha(dest), decoded_sha256=array_sha(decoded),
                 relative_rms=float(np.sqrt(stats["nmse"])) if stats["nmse"] is not None else None,
                 mean_error=float(np.mean(decoded.astype(np.float64)-x)), seconds=seconds,
                 individual_encoder_timing="MEASURED" if seconds is not None else "NOT MEASURED; enclosing phase wall retained",
                 row_artifact=str(rowfile.relative_to(out)), metadata=meta, **stats, **extra)
    dump(out/"rd/records"/(stem+".json"), entry)
    print(context["id"], context.get("source", "original"), name, f"D={entry['nmse']:.7f}" if entry["nmse"] is not None else "D=undefined", f"R={entry['total_bpw']:.6f}", flush=True)
    return entry


def manifest(out):
    return json.loads((out/"frozen-manifest.json").read_text())
