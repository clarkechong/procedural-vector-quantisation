"""Gated full-matrix experiments 32G/H/I; every point is a real byte stream."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch

from experiments.structure import codecs as old
from experiments.structure.decoder import frame, transform, unframe
from experiments.structure.sources import counterfactual
from experiments.structure.study import array_sha, dump
from experiments.global_rate import codecs
from experiments.global_rate.common import OUT, SEEDS, item, load, manifest, record
from experiments.global_rate.decoder import decode, factor_product


def progress(out, phase, value):
    dump(out/f"rd/{phase}.json", value)


def scale_audit(out):
    m = manifest(out)
    grid = list(codecs.SCALES)
    cases = [(load("smollm2", 0, p).reshape(-1, 256)[::9][:256], p) for p in ("down_proj", "o_proj")]
    rows = []
    for data, label in cases:
        base = np.maximum(np.sqrt(np.mean(data.astype(np.float64)**2, axis=1)), 2**-24)
        for name in m["local_maps"]:
            spec = m["frozen_maps"][name]
            for version, choices in (("old", [.9, 1., 1.1]), ("wide", grid), ("saturation", sorted(set(grid+np.geomspace(.5, 4., 39).tolist())))):
                start = time.perf_counter()
                raw = old.trellis(data, spec, multipliers=choices)
                meta, chunks, _ = unframe(raw)
                scale = np.frombuffer(chunks[0], "<f2").astype(np.float32)
                ratios = scale/base
                ids = np.argmin(abs(ratios[:, None]-np.asarray(choices)[None]), axis=1)
                entry = record(out, dict(id=f"scale-{label}", source="development", seed=0), f"{name}-{version}", raw, data, time.perf_counter()-start)
                entry.update(endpoint_fraction=float(np.mean((ids == 0) | (ids == len(choices)-1))),
                             fraction_outside_old_range=float(np.mean((ratios < .899) | (ratios > 1.101))))
                rows.append(entry)
    endpoint = max(r["endpoint_fraction"] for r in rows if r["method"].endswith("wide"))
    if endpoint > .01:
        # Symmetric widening shared by every competing map before confirmation.
        grid = sorted(set(grid+[.25, .3535533906, 5.6568542495, 8.]))
        additional = []
        for data, label in cases:
            base = np.maximum(np.sqrt(np.mean(data.astype(np.float64)**2, axis=1)), 2**-24)
            for name in m["local_maps"]:
                raw = old.trellis(data, m["frozen_maps"][name], multipliers=grid)
                row = record(out, dict(id=f"scale-{label}", source="development", seed=0), f"{name}-widened", raw, data)
                ratios = np.frombuffer(unframe(raw)[1][0], "<f2").astype(np.float32)/base
                ids = np.argmin(abs(ratios[:, None]-np.asarray(grid)[None]), axis=1)
                row["endpoint_fraction"] = float(np.mean((ids == 0) | (ids == len(grid)-1)))
                additional.append(row)
        rows += additional
        if max(r["endpoint_fraction"] for r in additional) > .01:
            raise AssertionError("widened scale grid still endpoint limited; stop before real scoring")
    summary = dict(status="PASS", multipliers=grid, rows=rows,
        selection="development weights only; identical frozen scale budget for all real-weight trellis maps/transforms", refined_saturation="39 log points plus original points on fixed development subset; exploratory optimization gap")
    dump(out/"verification/scale-policy.json", summary)


def grid(out):
    return json.loads((out/"verification/scale-policy.json").read_text())["multipliers"]


def local(out, context, x, cap=2.10, all_maps=True, include_vq=True):
    key = f"{context['id']}-{context.get('source', 'original')}-{context.get('seed', 0)}"
    dest = out/"rd/local"/(key+".json")
    if dest.exists():
        return json.loads(dest.read_text())
    m = manifest(out)
    choices = grid(out)
    rows = []
    for name in (m["local_maps"] if all_maps else ["e28b"]):
        start = time.perf_counter()
        raw = old.trellis(x, m["frozen_maps"][name], multipliers=choices)
        rows.append(record(out, context, f"local-{name}", raw, x, time.perf_counter()-start))
    for learned, symmetric, label in ((False, False, "gaussian"), (True, False, "fitted"), (False, True, "zero-inclusive")):
        start = time.perf_counter()
        raw, audit = codecs.scalar_stream(x, 2, choices, learned, symmetric)
        rows.append(record(out, context, "scalar-"+label, raw, x, time.perf_counter()-start, scale_audit=audit))
    # E32 group-scale alternatives, independently fitted dictionary and rounded assignments.
    for group in (64, 512, 1024):
        start = time.perf_counter()
        raw = old.scalar(x, bits=2, group=group, learned=True)
        rows.append(record(out, context, f"scalar-group{group}", raw, x, time.perf_counter()-start,
                           scale_policy="six deterministic least-squares alternations from RMS; same E32 group-scale comparator"))
    if include_vq:
        start = time.perf_counter()
        table, training = old.fit_vq(x, d=4, k=256, seed=323400)
        raw = old.vq(x, table=table)
        rows.append(record(out, context, "vq4-adapted", raw, x, time.perf_counter()-start, training=training))
    feasible = [r for r in rows if r["total_bpw"] <= cap]
    if not feasible:
        raise ValueError("no feasible local point")
    result = dict(context=context, rows=rows, best=min(feasible, key=lambda r:r["nmse"]))
    dump(dest, result)
    return result


def factor_diagnostics(out, context, x):
    dest = out/"rd/factors"/(context["id"]+f"-{context.get('source', 'original')}-{context.get('seed', 0)}.json")
    cache = dest.with_suffix(".npz")
    if dest.exists() and cache.exists():
        info = json.loads(dest.read_text())
        data = np.load(cache)
        return (data["u"], data["s"], data["vt"]), info
    start = time.perf_counter()
    u, s, vt = codecs.svd(x)
    energy = float(np.sum(x.astype(np.float64)**2))
    audits = []
    if max(x.shape) > 2048:
        for seed, iterations in ((323501, 10), (323502, 16)):
            u2, s2, vt2 = codecs.svd(x, seed=seed, iterations=iterations)
            relative = abs(np.sum(s2*s2)-np.sum(s*s))/max(np.sum(s2*s2), 1e-300)
            audits.append(dict(seed=seed, iterations=iterations, captured_energy_relative_change=float(relative)))
            if np.sum(s2*s2) > np.sum(s*s):
                u, s, vt = u2, s2, vt2
            if relative <= .005:
                break
    points = []
    ranks = [r for r in codecs.RANKS if 0 < r <= len(s)]
    for rank in ranks:
        for precision in ("fp16", "int8", "int4"):
            variants = []
            for balance in (False, True):
                raw = codecs.encode_factors(u, s, vt, rank, precision, balance)
                product = factor_product(raw)
                sse = float(np.sum((x.astype(np.float64)-product.astype(np.float64))**2))
                variants.append((sse, raw, balance))
            sse, raw, balanced = min(variants, key=lambda v:v[0])
            name = f"rank{rank}-{precision}"
            row = record(out, context, name, raw, x, rank=rank, precision=precision, balanced=balanced,
                         factor_product_sse=sse, residual_energy_fraction=sse/energy,
                         continuous_rank_tail_estimate=energy-float(np.sum(s[:rank]**2)),
                         energy_heuristic=(sse/energy)*2**(2*8*len(raw)/x.size),
                         gauge_trials=[dict(sse=v[0], balanced=v[2]) for v in variants])
            points.append(row)
    info = dict(points=points, svd_seed=323500, initial_iterations=6, repeated_audits=audits,
                approximate=max(x.shape) > 2048, energy_stable=not audits or audits[-1]["captured_energy_relative_change"] <= .005,
                seconds=time.perf_counter()-start, singular_values=s, orthogonality_u=float(np.linalg.norm(u.T@u-np.eye(len(s)))),
                orthogonality_v=float(np.linalg.norm(vt@vt.T-np.eye(len(s)))))
    if context.get("source")=="common-rows-columns" and not info["approximate"]:
        original=out/"rd/factors"/(context["id"]+"-original-0.json")
        if original.exists():
            expected=np.asarray(json.loads(original.read_text())["singular_values"])
            np.testing.assert_allclose(s,expected,rtol=1e-10,atol=1e-11)
            info["common_permutation_spectrum_invariance"]="PASS"
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, u=u, s=s, vt=vt)
    dump(dest, info)
    return (u, s, vt), info


def encode_global(out, context, x, factor_row, budget, label, spec=None, kind="trellis"):
    label += "-v2"
    factor = (out/factor_row["stream"]).read_bytes()
    base = factor_product(factor)
    bank = codecs.Bank(x-base, kind, spec=manifest(out)["frozen_maps"]["e28b"] if spec is None else spec,
                       multipliers=grid(out), offset=base,
                       cache=out/"rd/encoder-cache"/f"{context['id']}-{context.get('source', 'original')}-{context.get('seed',0)}-{kind}-{hashlib.sha256(factor).hexdigest()[:16]}")
    zero = frame(dict(codec="zero", shape=list(x.shape)), [])
    overhead = len(codecs.hybrid(factor, zero))-len(zero)
    if budget-overhead < len(zero):
        return None
    start = time.perf_counter()
    if kind=="vq":
        from experiments.global_rate.vq_rate import encode
        residual,allocation=encode(x-base,budget-overhead-32,offset=base)
    else:
        residual, allocation = bank.mixed(budget-overhead)
    raw = codecs.hybrid(factor, residual)
    if len(raw) > budget:
        # Wrapper decimal lengths may have grown; exact reallocation fixes it.
        residual, allocation = bank.mixed(budget-overhead-(len(raw)-budget)-8)
        raw = codecs.hybrid(factor, residual)
    assert len(raw) <= budget
    row = record(out, context, label, raw, x, time.perf_counter()-start, rank=factor_row["rank"], precision=factor_row["precision"],
                 allocation=allocation, factor_bytes=len(factor), residual_bytes=len(residual), budget_bytes=budget,
                 decoded_factor_residual_energy=float(np.sum((x.astype(np.float64)-base)**2)),
                 factor_stream=factor_row["stream"], encoder_work=bank.seconds)
    return row


def select_factors(points, x, baseline):
    feasible = [p for p in points if p["total_bpw"] < min(1.25, baseline["total_bpw"]-.15)]
    selected = []
    for precision in ("fp16", "int8", "int4"):
        options = [p for p in feasible if p["precision"] == precision]
        if not options:
            continue
        for p in (min(options, key=lambda p:p["rank"]), max(options, key=lambda p:p["rank"])):
            if p not in selected:
                selected.append(p)
    prioritized = sorted(feasible, key=lambda p:p["energy_heuristic"])
    for p in prioritized:
        if p not in selected:
            selected.append(p)
            if len(selected) >= 8:
                break
    rejected = [p for p in feasible if p not in selected]
    if rejected:
        selected.append(rejected[np.random.default_rng(323701).integers(len(rejected))])
    return selected[:9], rejected


def global_matrix(out, context, x, all_maps=True, short=False, frozen_rule=None):
    name = f"{context['id']}-{context.get('source','original')}-{context.get('seed',0)}"
    dest = out/"rd/global"/(name+".json")
    if dest.exists():
        prior=json.loads(dest.read_text())
        if prior.get("allocator_version")=="fixed-or-mixed-v2":
            return prior
        backup=dest.with_name("v1-"+dest.name)
        if not backup.exists():
            backup.write_bytes(dest.read_bytes())
    local_result = local(out, context, x, all_maps=all_maps, include_vq=True)
    baseline = local_result["best"]
    _, info = factor_diagnostics(out, context, x)
    # Rate target kept near the actual strongest point; no padding to match rate.
    budget = min(math.floor(2.10*x.size/8), math.floor((baseline["total_bpw"]+.012)*x.size/8))
    selected, rejects = select_factors(info["points"], x, baseline)
    if frozen_rule is not None:
        selected = [p for p in info["points"] if p["rank"] == frozen_rule["rank"] and p["precision"] == frozen_rule["precision"]]
    if short:
        selected = sorted(selected, key=lambda p:p["energy_heuristic"])[:1]
    rows = []
    for i, factor in enumerate(selected):
        row = encode_global(out, context, x, factor, budget, f"factor-first-r{factor['rank']}-{factor['precision']}")
        if row:
            rows.append(row)
            progress(out, "global-progress", dict(current=name, candidates_complete=len(rows), target=len(selected)))
    # Correction-first followed by two residual encodes; fixed iteration count.
    if not short and frozen_rule is None and rows:
        best = min(rows, key=lambda r:r["nmse"])
        rank, precision = best["rank"], best["precision"]
        # Start from the competitive local map under the *same residual budget*.
        factor_bytes = best["factor_bytes"]
        local_bank = codecs.Bank(x, "trellis", manifest(out)["frozen_maps"]["e28b"], grid(out))
        q, _ = local_bank.mixed(max(256, budget-factor_bytes-256))
        for iteration in range(2):
            residual = x-decode(q).astype(np.float32)
            u, s, vt = codecs.svd(residual, rank=rank, seed=323720+iteration)
            factor = codecs.encode_factors(u, s, vt, rank, precision)
            fr = record(out, context, f"correction-factor-{iteration}-v2", factor, x, rank=rank, precision=precision)
            candidate = encode_global(out, context, x, fr, budget, f"correction-r{rank}-{precision}-iter{iteration}")
            if candidate:
                rows.append(candidate)
                q = unframe((out/candidate["stream"]).read_bytes())[1][1]
    best = min(rows, key=lambda r:r["nmse"]) if rows else None
    result = dict(allocator_version="fixed-or-mixed-v2", context=context, local=local_result, baseline=baseline, candidates=rows, best=best,
                  selected=[dict(rank=p["rank"], precision=p["precision"], heuristic=p["energy_heuristic"]) for p in selected],
                  rejected=[dict(rank=p["rank"], precision=p["precision"], heuristic=p["energy_heuristic"]) for p in rejects],
                  audit="one deterministic uniformly selected feasible reject in nine slots; rank-only diagnostics cover every tuple",
                  relative_gain=(baseline["nmse"]-best["nmse"])/baseline["nmse"] if best else None,
                  rate_matched=abs(baseline["total_bpw"]-best["total_bpw"]) <= .02 if best else False,
                  budget_bytes=budget)
    dump(dest, result)
    return result


def fixtures(out):
    cases = []
    m = manifest(out)
    for seed in (323801, 323802, 323803):
        rng = np.random.default_rng(seed)
        for rank, noise in ((0, 1.), (4, .1), (16, .5)):
            shape = (256, 1024)
            a = rng.normal(size=(shape[0], rank)).astype(np.float32)
            b = rng.normal(size=(rank, shape[1])).astype(np.float32)
            planted = a@b/max(1, np.sqrt(rank))
            x = (planted+noise*rng.normal(size=shape)).astype(np.float32)
            context = dict(id=f"planted-r{rank}-noise{noise}", source="original", seed=seed)
            bank = codecs.Bank(x, "scalar", multipliers=grid(out))
            budget = math.floor(2.10*x.size/8)
            raw, allocation = bank.mixed(budget)
            base = record(out, context, "local", raw, x, allocation=allocation)
            u, s, vt = codecs.svd(x, max(rank, 4))
            factor = codecs.encode_factors(u, s, vt, max(rank, 4), "int8")
            fr = record(out, context, "factors", factor, x, rank=max(rank, 4), precision="int8")
            candidate = encode_global(out, context, x, fr, budget, "global", kind="scalar")
            cases.append(dict(seed=seed, rank=rank, noise=noise, baseline=base, hybrid=candidate,
                              gain=(base["nmse"]-candidate["nmse"])/base["nmse"]))
    # Complete Llama-sized planted amortization; no region substitute.
    rng = np.random.default_rng(323804)
    shape, rank = (4096, 11008), 16
    a = rng.normal(size=(shape[0], rank)).astype(np.float32)
    b = rng.normal(size=(rank, shape[1])).astype(np.float32)/np.sqrt(rank)
    x = (a@b+.2*rng.normal(size=shape)).astype(np.float32)
    context = dict(id="planted-llama-shape", source="original", seed=323804)
    budget = math.floor(2.10*x.size/8)
    bank = codecs.Bank(x, "scalar", multipliers=grid(out))
    raw, info = bank.mixed(budget)
    baseline = record(out, context, "local", raw, x, allocation=info)
    # Known factors distinguish representation sensitivity from SVD optimization.
    scale = np.linalg.norm(b, axis=1)
    factor = codecs.encode_factors(a, scale**2, b/scale[:, None]**2, rank, "fp16", balance=False)
    fr = record(out, context, "known-factor", factor, x, rank=rank, precision="fp16")
    candidate = encode_global(out, context, x, fr, budget, "known-global", kind="scalar")
    gain = (baseline["nmse"]-candidate["nmse"])/baseline["nmse"]
    positives = [r for r in cases if r["rank"] > 0]
    if min(r["gain"] for r in positives) <= .10 or gain <= .10:
        raise AssertionError("planted full-rate sensitivity failed")
    dump(out/"verification/planted.json", dict(status="PASS", cases=cases, full_shape=dict(shape=shape, rank=rank, baseline=baseline, hybrid=candidate, gain=gain),
        scope="scalar-residual calibration and planted full-matrix amortization; not evidence for real source structure; IID negatives retained",
        gf16_copy="E32 immutable fixture artifacts verified by hash; pairwise independence is not incompressibility"))


def global_pilot(out):
    start = time.perf_counter()
    results = []
    for context in manifest(out)["development"]:
        x = load(context["model"], context["layer"])
        results.append(global_matrix(out, dict(context, source="original", seed=0), x))
        dump(out/"rd/global-pilot-progress.json", dict(results=results, elapsed=time.perf_counter()-start))
    # Shortlisted fixed rank/precision tested on three exact global permutations,
    # plus common row/column and moment controls on the designated development Smol.
    controls = []
    not_run_controls = []
    for result in results:
        context = result["context"]
        x = load(context["model"], context["layer"])
        rule = result["best"]
        if context["model"] == "llama2" and result["relative_gain"] < .05:
            not_run_controls.append(dict(matrix=context["id"], reason="no >=5% development gain; large configuration not shortlisted; reserve bounded pilot budget for preplanned rate ladder"))
            continue
        for seed in SEEDS:
            y, _ = counterfactual(x, "global", seed)
            controls.append(global_matrix(out, dict(context, source="global", seed=seed), y, short=True, frozen_rule=rule))
        if context["model"] == "smollm2" and context["layer"] == 0:
            for kind in ("common-rows-columns", "iid-matched", "hetero-matched"):
                y, _ = counterfactual(x, kind, SEEDS[0])
                controls.append(global_matrix(out, dict(context, source=kind, seed=SEEDS[0]), y, short=True, frozen_rule=rule))
    summaries = []
    for model in ("smollm2", "llama2"):
        originals = [r for r in results if r["context"]["model"] == model]
        interactions = []
        for r in originals:
            matches = [c for c in controls if c["context"]["id"] == r["context"]["id"] and c["context"]["source"] == "global"]
            gain = r["baseline"]["nmse"]-r["best"]["nmse"]
            if matches:
                interactions.append(gain-np.mean([c["baseline"]["nmse"]-c["best"]["nmse"] for c in matches]))
        summaries.append(dict(model=model, median_relative_gain=float(np.median([r["relative_gain"] for r in originals])),
                              mean_interaction=float(np.mean(interactions)) if interactions else None, interactions=interactions, all_rate_matched=all(r["rate_matched"] for r in originals)))
    qualifies = all(s["median_relative_gain"] >= .10 and s["mean_interaction"] is not None and s["mean_interaction"] > 0 and s["all_rate_matched"] for s in summaries)
    dump(out/"rd/global-pilot.json", dict(status="PASS" if qualifies else "FAIL", results=results, controls=controls, summaries=summaries,
        confirmation="eligible" if qualifies else "NOT RUN: bounded development pilot did not meet structural continuation gate",
        seconds=time.perf_counter()-start, not_run_controls=not_run_controls, limitations="development small n, large matrix actually encoded with charged factors; no blind replication claim; absent shuffle interactions are unmeasured, not zero"))


def rates(out):
    phase_start=time.perf_counter()
    prior_reserved=sum(json.loads((out/"timing"/(name+".json")).read_text())["wall_seconds"]
                       for name in ("scale","fixtures","global-development-attempt","global")
                       if (out/"timing"/(name+".json")).exists())
    budget_skips=[]
    results = []
    for context in (manifest(out)["development"][0], manifest(out)["development"][-1]):
        x = load(context["model"], context["layer"])
        name = context["id"]+"-original-0"
        g = json.loads((out/"rd/global"/(name+".json")).read_text())
        points = json.loads((out/"rd/factors"/(name+".json")).read_text())["points"]
        banks = {}
        for kind,name in (("scalar","scalar-fitted"),("trellis","local-e28b")):
            cache=out/"rd/encoder-cache"/(context["id"]+"-local-"+kind)
            cached=cache/"bits2.bin"
            row=next(r for r in g["local"]["rows"] if r["method"]==name)
            raw=(out/row["stream"]).read_bytes()
            if row["source_sha256"]!=array_sha(x):raise AssertionError("local bank source mismatch")
            cache.mkdir(parents=True,exist_ok=True)
            if cached.exists() and cached.read_bytes()!=raw:raise AssertionError("fixed local cache mismatch")
            cached.write_bytes(raw)
            banks[kind]=codecs.Bank(x,kind,manifest(out)["frozen_maps"]["e28b"],grid(out),max_bits=3,cache=cache)
        for cap in (.60, 1.10, 3.10, 2.10):
            context_rate = dict(context, source="original", seed=0)
            budget = math.floor(cap*x.size/8)
            local_rows = []
            for kind, bank in banks.items():
                raw, allocation = bank.mixed(budget)
                local_rows.append(record(out, context_rate, f"rate{cap}-{kind}", raw, x, allocation=allocation, cap=cap))
                for bits, entry in bank.items.items():
                    if bits and len(entry["payload"]) <= budget:
                        local_rows.append(record(out, context_rate, f"rate{cap}-{kind}-fixed{bits}", entry["payload"], x, cap=cap))
            # Full-matrix table amortization is especially important below1bpw;
            # a zero/one-bit mixture alone would be a weak low-rate comparator.
            k = {.60:4, 1.10:16, 2.10:256, 3.10:4096}[cap]
            start = time.perf_counter()
            table, training = old.fit_vq(x, d=4, k=k, seed=323400)
            raw = old.vq(x, table=table, d=4, k=k)
            vq_row = record(out, context_rate, f"rate{cap}-vq4-k{k}", raw, x, time.perf_counter()-start, cap=cap, training=training)
            if len(raw) <= budget:
                local_rows.append(vq_row)
            if cap == 2.10:
                local_rows += [r for r in g["local"]["rows"] if r["total_bpw"] <= cap]
            if cap<=1.10:
                from experiments.global_rate.vq_rate import encode
                raw,allocation=encode(x,budget)
                local_rows.append(record(out,context_rate,f"rate{cap}-mixed-vq4",raw,x,allocation=allocation,cap=cap))
            baseline = min(local_rows, key=lambda r:r["nmse"])
            target = min(budget, math.floor((baseline["total_bpw"]+.012)*x.size/8))
            candidates = []
            allocations = []
            seen = set()
            for fraction in (.025, .05, .10, .20, .40):
                feasible = [p for p in points if p["total_bpw"] < min(cap-.15, baseline["total_bpw"]-.10)]
                if not feasible:
                    continue
                factor = min(feasible, key=lambda p:abs(p["total_bpw"]-fraction*cap))
                identity = (factor["rank"], factor["precision"])
                allocations.append(dict(requested_fraction=fraction, achieved_factor_bpw=factor["total_bpw"], rank=identity[0], precision=identity[1],
                                        reused_existing_tuple=identity in seen))
                if identity in seen:
                    continue
                seen.add(identity)
                factor_raw=(out/factor["stream"]).read_bytes()
                cache=out/"rd/encoder-cache"/f"{context['id']}-original-0-trellis-{hashlib.sha256(factor_raw).hexdigest()[:16]}"
                residual_budget=target-len(factor_raw)-256
                tiles=(x.size+255)//256
                needed=set()
                for low in range(min(4,math.ceil(max(0,8*residual_budget/x.size)))):
                    if (3+32*low)*tiles+128<=residual_budget:needed.update((low,low+1))
                missing=[b for b in needed if b and not (cache/f"bits{b}.bin").exists()]
                estimate=sum(300 if b==1 else 280 for b in missing)*(x.size/(4096*11008))+15
                remaining=14400-prior_reserved-(time.perf_counter()-phase_start)
                if remaining<estimate:
                    budget_skips.append(dict(matrix=context["id"],cap=cap,rank=identity[0],precision=identity[1],
                        reason="remaining shared4hour occupied pilot reservation below estimated new encodes",remaining_seconds=remaining,estimated_seconds=estimate))
                    continue
                candidate = encode_global(out, context_rate, x, factor, target,
                                          f"rate{cap}-global-r{identity[0]}-{identity[1]}")
                if candidate:
                    candidates.append(candidate)
                if cap<=1.10:
                    vq_candidate=encode_global(out,context_rate,x,factor,target,
                        f"rate{cap}-global-r{identity[0]}-{identity[1]}-vqresidual",kind="vq")
                    if vq_candidate:candidates.append(vq_candidate)
            for row in candidates:
                row["relative_gain_vs_local"]=(baseline["nmse"]-row["nmse"])/baseline["nmse"]
                row["pair_rate_delta_bpw"]=row["total_bpw"]-baseline["total_bpw"]
                row["rate_matched"]=abs(row["pair_rate_delta_bpw"])<=min(.02,.02*cap)
            matched=[r for r in candidates if r["rate_matched"]]
            best_overall=min(candidates,key=lambda r:r["nmse"]) if candidates else None
            best = min(matched, key=lambda r:r["nmse"]) if matched else best_overall
            result = dict(matrix=context["id"], cap=cap, baseline=baseline, candidates=candidates, allocations=allocations, best=best,
                          best_overall=best_overall,best_matched=min(matched,key=lambda r:r["nmse"]) if matched else None,
                          rank_only_feasible=[p for p in points if p["total_bpw"]<=cap],
                          relative_gain=(baseline["nmse"]-best["nmse"])/baseline["nmse"] if best else None,
                          rate_matched=abs(baseline["total_bpw"]-best["total_bpw"]) <= min(.02, .02*cap) if best else False)
            results.append(result)
            dump(out/"rd/rates-progress.json", results)
    dump(out/"rd/rates.json", dict(status="COMPLETE" if not budget_skips else "INCONCLUSIVE", results=results,budget_skips=budget_skips,
        shared_pilot_reserved_seconds=prior_reserved+(time.perf_counter()-phase_start),
        v2="NOT RUN: optional new V2 map; .60 includes real charged4DVQ and zero/one mixed payload", caveat="bounded local residual modes0/1/2/3;4bit remains E32 verified component and hardware anchor, not pilot3/4mixed upgrade; no interpolation or general frontier-optimality claim"))


def projection(out):
    results = []
    skipped = []
    start_phase = time.perf_counter()
    attention = manifest(out)["attention"]
    extension = out/"verification/attention-extension.json"
    if extension.exists():
        attention += json.loads(extension.read_text())["matrices"]
    for context in attention:
        x = load(context["model"], context["layer"], context["projection"])
        contexts = [("original", 0)]
        if context["projection"] == "o_proj" and context["model"] == "smollm2":
            contexts += [(kind, seed) for kind in ("global", "within-row") for seed in SEEDS[:2]]
        for kind, seed in contexts:
            # Admit complete contexts only. Six full trellis encodes dominate
            # this stage; use the measured large-matrix time conservatively.
            estimate = 6*300*x.size/(4096*11008)+30
            remaining = 3600-(time.perf_counter()-start_phase)
            if remaining < estimate:
                skipped.append(dict(matrix=context["id"],source=kind,seed=seed,
                    remaining_seconds=remaining,estimated_seconds=estimate,
                    reason="one-hour full-projection reservation; no regional substitution"))
                continue
            y = x if kind == "original" else counterfactual(x, kind, seed)[0]
            ctx = dict(context, source=kind, seed=seed)
            loc = local(out, ctx, y, all_maps=True, include_vq=True)
            transform_rows=[]
            for geometry in ("rht16", "dct16"):
                start = time.perf_counter()
                raw = old.trellis(y, "1mad", geometry=geometry, multipliers=grid(out))
                row = record(out, ctx, geometry+"-1mad", raw, y, time.perf_counter()-start)
                transform_rows.append(row)
                results.append(dict(context=ctx, baseline=loc["best"], challenger=row,
                    relative_gain=(loc["best"]["nmse"]-row["nmse"])/loc["best"]["nmse"], rate_matched=abs(loc["best"]["total_bpw"]-row["total_bpw"]) <= .02))
            if kind == "original":
                from experiments.global_rate.projection_diagnostics import scales,covariance
                energy = y.astype(np.float64)**2
                rms = np.sqrt(np.mean(energy))
                statistics = dict(row_rms=np.sqrt(energy.mean(1)), column_rms=np.sqrt(energy.mean(0)),
                    kurtosis=float(np.mean(y.astype(np.float64)**4)/np.mean(energy)**2),
                    outlier_energy_fraction=float(energy[abs(y) > 4*rms].sum()/energy.sum()),
                    local_scale_heterogeneity=float(np.std(np.sqrt(energy.reshape(-1, 256).mean(1)))/rms))
                statistics["weight_local16_covariance"]=covariance(y)
                statistics["scale_choices"]=scales(out,y,[*loc["rows"],*transform_rows],grid(out))
                dump(out/"rd/projection-statistics"/(context["id"]+".json"), statistics)
            dump(out/"rd/projection-progress.json", results)
    dump(out/"rd/projection.json", dict(status="INCONCLUSIVE" if skipped else "COMPLETE", results=results,
        budget_seconds=3600,wall_seconds=time.perf_counter()-start_phase,budget_skips=skipped,
        scope="full Smol attention locked re-evaluation on exposed checkpoint; local16x16 transforms, not native QTIP", llama_attention="three full original projections, exploratory cross-model check; no Llama shuffle interaction or functional claim"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("scale", "fixtures", "global", "rates", "projection"))
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    torch.set_num_threads(2)
    start = time.perf_counter()
    try:
        dict(scale=scale_audit, fixtures=fixtures, global_=global_pilot, rates=rates, projection=projection)["global_" if args.phase == "global" else args.phase](args.out)
    finally:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        dump(args.out/f"timing/{args.phase}.json", dict(wall_seconds=time.perf_counter()-start, cpu_seconds=ru.ru_utime+ru.ru_stime, gpu_exclusive_process=True))


if __name__ == "__main__":
    main()
