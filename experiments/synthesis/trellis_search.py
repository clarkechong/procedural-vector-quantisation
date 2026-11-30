"""Independent numerical-map synthesis with measured screening and holdouts.

Stages a/b/c search constants, families, and typed straight-line DAGs. The
reference programs are loaded only after a search population has been fixed.
Statistical evaluation uses CPU NumPy; every trellis score uses the MI300X.
"""

import argparse
from collections import Counter
from dataclasses import replace
import heapq
import gzip
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import spearmanr
import torch

from experiments.synthesis.computational import (Op, Program, SIGNATURES, byte_mad,
                                                 execute, prune, references)
from experiments.synthesis.trellis_benchmark import (SEEDS, evaluate, gaussian, manifest,
                                                     summarize, write_csv, write_json)


FORBIDDEN = {34038481, 76625530, 89226354, 64248484, 996162400}
STATES = np.arange(65536, dtype=np.uint32)
FEATURE_NAMES = ("gaussian_w2", "mean_abs", "variance_error", "skew_abs", "kurtosis_error",
                 "coverage", "transition_correlation_abs", "sibling_correlation_abs",
                 "branch_mean_energy", "branch_min_error", "branch_max_gap", "bit_effect_min",
                 "bit_effect_mean", "bit_effect_max", "inactive_bits", "tail_fraction")


class Statistics:
    """Fixed state probes shared by all candidates; never observes target vectors."""

    def __init__(self):
        rng = np.random.default_rng(290290)
        self.marginal = rng.choice(65536, 4096, replace=False).astype(np.uint32)
        self.parents = rng.choice(65536, 512, replace=False).astype(np.uint32)
        self.children = ((self.parents[:, None] << 2) & 65535) | np.arange(4, dtype=np.uint32)
        self.flips = self.marginal[:128][None] ^ (np.uint32(1) << np.arange(16, dtype=np.uint32)[:, None])
        self.inputs = np.r_[self.marginal, self.parents, self.children.reshape(-1), self.flips.reshape(-1)]
        self.quantiles = ndtri((np.arange(4096) + 0.5) / 4096).astype(np.float32)
        self.normal4 = ndtri((np.arange(4) + 0.5) / 4).astype(np.float32)

    def measure(self, program, normalize=False):
        y = execute(program, self.inputs)
        if not np.isfinite(y).all():
            return None
        marginal = y[:4096]
        mean = float(marginal.mean(dtype=np.float64))
        std = float(marginal.std(dtype=np.float64))
        if std < 1e-8 or std > 1e30:
            return None
        if normalize:
            n = len(program.ops)
            program = Program((*program.ops, Op("FSUB", (f"r{n-1}", mean)),
                                Op("FMUL", (f"r{n}", 1 / std))), program.label).validate()
            y = (y - np.float32(mean)) * np.float32(1 / std)
            marginal = y[:4096]
        v = float(np.var(marginal, dtype=np.float64))
        if v < 1e-8 or not np.isfinite(v):
            return None
        central = (marginal - marginal.mean()) / np.sqrt(v)
        parent = y[4096:4608]
        child = y[4608:6656].reshape(512, 4)
        changed = y[6656:].reshape(16, 128)
        # Standardized bit influence and transition/sibling covariance probes.
        effects = np.mean(np.minimum((changed - marginal[:128][None])**2 / v, 100), axis=1)
        pc = (parent - marginal.mean()) / np.sqrt(v)
        cc = (child - marginal.mean()) / np.sqrt(v)
        sibling = [abs(float(np.mean(cc[:, i] * cc[:, j]))) for i in range(4) for j in range(i)]
        sorted_child = np.sort(child, axis=1)
        features = np.array([
            np.mean((np.sort(marginal) - self.quantiles)**2),
            abs(float(marginal.mean())), abs(v - 1), abs(float(np.mean(central**3))),
            abs(float(np.mean(central**4)) - 3),
            1 - len(np.unique(marginal)) / len(marginal),
            abs(float(np.mean(pc[:, None] * cc))), np.mean(sibling),
            np.mean(np.mean(cc, axis=1)**2),
            np.mean((sorted_child - self.normal4)**2),
            np.mean(np.max(np.diff(sorted_child, axis=1), axis=1)),
            np.min(effects), np.mean(effects), np.max(effects),
            np.sum(effects < 1e-10), np.mean(np.abs(marginal) > 2.5),
        ], dtype=np.float64)
        if not np.isfinite(features).all():
            return None
        return program, features


def literal(rng):
    common = [0, 1, 2, 3, 7, 8, 15, 16, 24, 31, 32, 255, 65535, 0xffffffff,
              0x55555555, 0xaaaaaaaa, 0x80000000]
    return int(rng.choice(common)) if rng.random() < 0.25 else int(rng.integers(0, 2**32))


def output(ops, register, reduction):
    if reduction in ("BYTESUM", "HALFSUM", "POPCOUNT"):
        ops.append(Op(reduction, (register,)))
        register = f"r{len(ops)-1}"
        ops.append(Op("UTOF", (register,)))
    else:
        ops.append(Op(reduction, (register,)))
    return ops


def family_program(rng):
    family = str(rng.choice(("lcg", "xorshift", "multiplicative", "polynomial",
                              "reductions", "float-fields", "hybrid", "boolean")))
    a, b = int(rng.integers(0, 2**32)), int(rng.integers(0, 2**32))
    shift = int(rng.integers(1, 32))
    reduction = str(rng.choice(("BYTESUM", "POPCOUNT", "HALFSUM", "ITOF", "I8TOF"),
                              p=(.35, .35, .10, .10, .10)))
    if family == "lcg":
        ops = [Op("MAD", ("s", a, b))]
    elif family == "xorshift":
        ops = [Op("SHR", ("s", shift)), Op("XOR", ("s", "r0")),
               Op("MAD", ("r1", a, b))]
    elif family == "multiplicative":
        ops = [Op("MUL", ("s", a)), Op("SHR", ("r0", shift)), Op("XOR", ("r0", "r1"))]
    elif family == "polynomial":
        ops = [Op("ADD", ("s", int(rng.integers(0, 65536)))), Op("MUL", ("s", "r0")),
               Op("MAD", ("r1", a, b))]
    elif family == "reductions":
        ops = [Op("MUL", ("s", a)), Op("ROTL", ("r0", shift)), Op("ADD", ("r1", b))]
    elif family == "float-fields":
        # Random sign/mantissa/exponent layouts; no QTIP masks or constants.
        exponent_bits = int(rng.integers(0, 4))
        halfmask = 0x8000 | ((1 << (10 + exponent_bits)) - 1)
        exponent = int(rng.integers(8, 16)) << 10
        biaslo = exponent | int(rng.integers(0, 1024))
        biashi = exponent | int(rng.integers(0, 1024))
        ops = [Op("MAD", ("s", a, b)), Op("AND", ("r0", halfmask | (halfmask << 16))),
               Op("XOR", ("r1", biaslo | (biashi << 16))), Op("BITCAST_F16X2", ("r2",)),
               Op("HADD", ("r3",))]
        return Program(tuple(ops), family).validate()
    elif family == "hybrid":
        ops = [Op("MAD", ("s", a, b)), Op("ROTL", ("r0", shift)), Op("XOR", ("r1", "s"))]
    else:
        ops = [Op("ROTL", ("s", shift)), Op("XOR", ("r0", b)), Op("MUL", ("r1", a))]
    return Program(tuple(output(ops, f"r{len(ops)-1}", reduction)), family).validate()


def random_program(rng):
    """Typed DAG growth across the full grammar; no mixer/reduction template."""
    registers = {"u32": ["s"], "f32": [], "f16x2": []}
    ops = []
    length = int(rng.integers(2, 10))
    for step in range(length):
        available = [code for code, (inputs, result) in SIGNATURES.items()
                     if all(registers[t] for t in inputs)
                     and (step != length - 1 or result == "f32")]
        code = str(rng.choice(available))
        inputs, result = SIGNATURES[code]
        args = []
        for position, t in enumerate(inputs):
            if position > 0 and t != "f16x2" and rng.random() < .6:
                a = literal(rng) if t == "u32" else float(np.float16(rng.normal()))
                if code in ("SHL", "SHR", "ROTL", "BFE"):
                    a &= 31
                args.append(a)
            else:
                # Prefer the most recent value of the correct type, allowing forks.
                args.append(registers[t][-1] if rng.random() < .65 else str(rng.choice(registers[t])))
        ops.append(Op(code, tuple(args)))
        registers[result].append(f"r{step}")
    return prune(Program(tuple(ops), "general-dag").validate())


def mutate(program, rng, constants_only=False):
    ops = list(program.ops)
    sites = [(i, j) for i, op in enumerate(ops) for j, a in enumerate(op.args)
             if isinstance(a, int) and SIGNATURES[op.code][0][j] == "u32"]
    if not sites:
        return random_program(rng)
    i, j = sites[int(rng.integers(len(sites)))]
    args = list(ops[i].args)
    value = args[j]
    mode = int(rng.integers(3))
    if mode == 0:
        value ^= 1 << int(rng.integers(32))
    elif mode == 1:
        value = (value + int(rng.integers(-65536, 65537))) & 0xffffffff
    else:
        value = int(rng.integers(2**32))
    args[j] = value
    code = ops[i].code
    if not constants_only and rng.random() < .3:
        equivalents = [op for op, sig in SIGNATURES.items() if sig == SIGNATURES[code]]
        code = str(rng.choice(equivalents))
    ops[i] = Op(code, tuple(args))
    # Remove old normalization when re-normalizing evolved families/DAGs.
    if not constants_only and len(ops) > 2 and ops[-1].code == "FMUL" and ops[-2].code == "FSUB":
        ops = ops[:-2]
    return prune(Program(tuple(ops), program.label).validate())


def heuristic(features):
    f = features
    return float(f[0] + .04*f[6] + .08*f[7] + .03*f[8] + .01*f[14] + .003*max(0, 1-f[11]))


def feature_transform(x):
    # Compress heavy-tailed bad-program features; record exact transformation.
    return np.log1p(np.maximum(np.asarray(x), 0))


class Proxy:
    def __init__(self, mean, std, coef, clip=8.0):
        self.mean, self.std, self.coef = map(np.asarray, (mean, std, coef))
        self.clip = clip

    def predict(self, x):
        z = (feature_transform(x) - self.mean) / self.std
        if self.clip is not None:
            z = np.clip(z, -self.clip, self.clip)
        return np.c_[np.ones(len(np.atleast_2d(z))), np.atleast_2d(z)] @ self.coef

    def to_dict(self):
        return dict(features=FEATURE_NAMES, transform="log1p(max(x,0))", mean=self.mean.tolist(),
                    std=self.std.tolist(), coefficients=self.coef.tolist(), z_clip=self.clip)


def fit_proxy(x, y, legacy=False):
    x = feature_transform(x)
    mean, std = x.mean(0), x.std(0)
    # A normalized training corpus has near-zero variance-error variance. A
    # tiny denominator lets that nuisance feature dominate raw MAD candidates.
    std = np.maximum(std, 1e-6 if legacy else .05)
    z = np.c_[np.ones(len(x)), (x - mean) / std]
    if not legacy:
        z[:, 1:] = np.clip(z[:, 1:], -8, 8)
    penalty = np.eye(z.shape[1]) * 5
    penalty[0, 0] = 0
    # Predict log distortion; low-distortion rank is separately audited.
    coef = np.linalg.solve(z.T @ z + penalty, z.T @ np.log(np.maximum(y, 1e-8)))
    return Proxy(mean, std, coef, clip=None if legacy else 8.0)


def screening_calibration(args, stats):
    out = args.out / "screening"
    if (out / "proxy.json").exists():
        obj = json.loads((out / "proxy.json").read_text())
        return Proxy(obj["mean"], obj["std"], obj["coefficients"], obj.get("z_clip"))
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEEDS["audit"])
    programs, features = [], []
    while len(programs) < args.calibration:
        raw_mad = not args.legacy_screening and rng.random() < 1/3
        if raw_mad:
            p = byte_mad(int(rng.integers(2**32)), int(rng.integers(2**32)), "byte-mad")
        else:
            p = family_program(rng) if rng.random() < .6 else random_program(rng)
        measured = stats.measure(p, normalize=not raw_mad)
        if measured:
            p, f = measured
            programs.append(p)
            features.append(f)
    write_json(out / "programs.json", [p.to_dict() for p in programs])
    np.save(out / "features.npy", features)
    print(f"screening calibration: {len(programs)} random programs, full 256-length trellis", flush=True)
    maps = np.stack([execute(p, STATES) for p in programs])
    # Some FP16 field maps can overflow outside the probes. Exclude explicitly.
    valid = np.isfinite(maps).all(1)
    if not valid.all():
        raise ValueError("calibration sample admitted a nonfinite all-state map")
    errors, elapsed, _ = evaluate(maps, gaussian("selection", args.calibration_vectors), args.batch)
    features, y = np.asarray(features), errors.mean(1)
    split = int(len(programs) * .75)
    model = fit_proxy(features[:split], y[:split], legacy=args.legacy_screening)
    prediction = model.predict(features[split:])
    true = y[split:]
    heuristic_pred = np.array([heuristic(f) for f in features[split:]])
    correlation = float(spearmanr(prediction, true).statistic)
    hc = float(spearmanr(heuristic_pred, true).statistic)
    cutoff = max(1, int(.1 * len(true)))
    kept = np.argsort(prediction)[:cutoff]
    actual = np.argsort(true)[:cutoff]
    best_quartile = true <= np.quantile(true, .25)
    selected_mask = np.zeros(len(true), dtype=bool)
    selected_mask[kept] = True
    diag = dict(full_length=256, vectors_per_program=args.calibration_vectors,
                training_programs=split, unseen_programs=len(true), elapsed_s=elapsed,
                heldout_spearman=correlation, heuristic_spearman=hc,
                best_decile_recall=float(len(set(kept) & set(actual)) / cutoff),
                good_threshold=.070, good_candidates=int(np.sum(true < .070)),
                good_false_rejection_rate=float(np.mean(~selected_mask[true < .070])) if np.any(true < .070) else None,
                best_quartile_enrichment=float(np.mean(best_quartile[kept]) / .25),
                acceptance="positive unseen rank correlation; actual rejected candidates still audited",
                note="random-program heldout split, same Gaussian vectors; not final fresh-vector confirmation")
    write_json(out / "diagnostics.json", diag)
    write_csv(out / "scores.csv", [dict(program=i, split="fit" if i < split else "unseen",
              mse=float(y[i]), prediction=float(model.predict(features[i:i+1])[0]),
              **dict(zip(FEATURE_NAMES, features[i]))) for i in range(len(y))])
    np.save(out / "errors.npy", errors)
    # Freeze the model trained on 75%; the evaluation partition stays unseen.
    if correlation < .2:
        raise RuntimeError("statistical screening has insufficient predictive value; diagnose before search")
    write_json(out / "proxy.json", model.to_dict())
    print("screening audit:", diag, flush=True)
    return model


def population(args, stage, stats, model):
    out = args.out / f"search-{stage}"
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "population.jsonl.gz"
    if corpus.exists():
        with gzip.open(corpus, "rt") as handle:
            records = [json.loads(s) for s in handle]
        if len(records) == args.candidates:
            return records
        raise RuntimeError("incomplete population; use a new output directory")
    rng = np.random.default_rng(SEEDS[f"search_{stage}"])
    elite = []
    records, seen, counts = [], set(), Counter()
    begin = time.perf_counter()
    with gzip.open(corpus, "wt", compresslevel=6) as handle:
        while len(records) < args.candidates:
            evolve = len(records) >= args.candidates // 2 and rng.random() < .8 and elite
            if evolve:
                parent = elite[int(rng.integers(len(elite)))][2]
                p = mutate(parent, rng, constants_only=stage == "a")
                origin = "evolution"
            elif stage == "a":
                p = byte_mad(int(rng.integers(2**32)), int(rng.integers(2**32)), "byte-mad")
                origin = "random"
            else:
                p = family_program(rng) if stage == "b" else random_program(rng)
                origin = "random"
            counts["attempts"] += 1
            if any(a in FORBIDDEN for op in p.ops for a in op.args if isinstance(a, int)):
                counts["excluded_reference_literal"] += 1
                continue
            if p.key in seen:
                counts["duplicate_syntax"] += 1
                continue
            seen.add(p.key)
            measured = stats.measure(p, normalize=stage != "a")
            if not measured:
                counts["invalid_or_constant"] += 1
                continue
            p, f = measured
            score = float(model.predict(f[None])[0])
            index = len(records)
            row = dict(index=index, origin=origin, key=p.key, program=p.to_dict(),
                       proxy=score, features=f.tolist())
            records.append(row)
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
            counts[p.label] += 1
            if len(elite) < 256:
                heapq.heappush(elite, (-score, index, p))
            elif score < -elite[0][0]:
                heapq.heapreplace(elite, (-score, index, p))
            if len(records) % 5000 == 0:
                handle.flush()
                print(f"28{stage}: screened {len(records)}/{args.candidates}; "
                      f"{len(records)/(time.perf_counter()-begin):.1f} programs/s", flush=True)
    write_json(out / "population-summary.json", dict(accepted=len(records), counts=counts,
        elapsed_s=time.perf_counter()-begin, evolution_starts_at=args.candidates//2,
        evolved_fraction_after_start=.8, elite=256, reference_population_injection=False,
        normalizer="fixed byte-sum analytic constants" if stage == "a" else
                   "shared mean and inverse std from fixed 4096-state probes, no target data"))
    return records


def program_of(record):
    return Program.from_dict(record["program"])


def stage_search(args, stage, records):
    out = args.out / f"search-{stage}"
    if (out / "selection.json").exists():
        return json.loads((out / "selection.json").read_text())
    # Always sample rejected candidates BEFORE seeing any trellis errors.
    scores = np.asarray([r["proxy"] for r in records])
    order = np.argsort(scores)
    if args.legacy_screening:
        selected = order[:args.shortlist]
    else:
        # Do not rely on precise regression ranking within a narrow good family.
        # Explicit exploration is part of the selection policy, not an audit.
        nmodel = args.shortlist // 2
        nheuristic = args.shortlist // 4
        model_ids = order[:nmodel]
        horder = np.argsort([heuristic(np.asarray(r["features"])) for r in records])
        hids = horder[~np.isin(horder, model_ids)][:nheuristic]
        picked = np.r_[model_ids, hids]
        remain = np.setdiff1d(np.arange(len(records)), picked)
        exploration = np.random.default_rng(SEEDS["audit"]+ord(stage)+100).choice(
            remain, args.shortlist-len(picked), replace=False)
        selected = np.r_[picked, exploration]
        write_json(out / "shortlist-policy.json", dict(policy="mixture", model=nmodel,
            heuristic=nheuristic, uniform_exploration=len(exploration),
            model_ids=model_ids.tolist(), heuristic_ids=hids.tolist(),
            exploration_ids=exploration.tolist()))
    rejected = np.setdiff1d(np.arange(len(records)), selected)
    rng = np.random.default_rng(SEEDS["audit"] + ord(stage))
    audit = rng.choice(rejected, min(args.reject_audit, len(rejected)), replace=False)
    ids = np.r_[selected, audit]
    maps = np.stack([execute(program_of(records[i]), STATES) for i in ids])
    if not np.isfinite(maps).all():
        valid = np.isfinite(maps).all(1)
        write_json(out / "nonfinite-full-state.json", ids[~valid].tolist())
        ids, maps = ids[valid], maps[valid]
    print(f"28{stage}: short trellis, {len(ids)} programs including {len(audit)} random rejects", flush=True)
    short, short_seconds, _ = evaluate(maps, gaussian("short", args.short_vectors, 64), args.batch)
    short_mean = short.mean(1)
    chosen_positions = np.argsort(short_mean)[:args.full_candidates]
    # Rejected audit gets full evaluations as well; never silently discard them.
    audit_positions = np.flatnonzero(np.isin(ids, audit))
    full_positions = np.unique(np.r_[chosen_positions, audit_positions])
    full_ids = ids[full_positions]
    full_maps = maps[full_positions]
    print(f"28{stage}: full trellis, {len(full_ids)} programs x {args.selection_vectors} vectors", flush=True)
    full, full_seconds, _ = evaluate(full_maps, gaussian("selection", args.selection_vectors), args.batch)
    mean = full.mean(1)
    winner_positions = np.argsort(mean)[:args.finalists]
    winners = []
    for j in winner_positions:
        i = int(full_ids[j])
        winners.append(dict(**records[i], selection=summarize(full[j]),
                            random_reject=bool(i in audit)))
    rejected_mask = np.isin(full_ids, audit)
    good = mean < .070
    diag = dict(short_elapsed_s=short_seconds, full_elapsed_s=full_seconds,
        short_spearman=float(spearmanr(short_mean[full_positions], mean).statistic),
        proxy_spearman_on_evaluated=float(spearmanr(scores[full_ids], mean).statistic),
        random_rejected_evaluated=int(sum(rejected_mask)),
        random_rejected_good=int(sum(good & rejected_mask)),
        random_rejected_good_rate=float(np.mean(good[rejected_mask])) if np.any(rejected_mask) else None,
        screened_good=int(sum(good & ~rejected_mask)),
        note="reject good rate estimates uniform rejected population, not global false-negative rate; "
             "shortlisted and audit results both eligible for selection")
    write_csv(out / "short-scores.csv", [dict(index=int(i), mse=float(m), random_reject=bool(i in audit))
                                         for i, m in zip(ids, short_mean)])
    write_csv(out / "selection-scores.csv", [dict(index=int(i), **summarize(e), random_reject=bool(i in audit))
                                             for i, e in zip(full_ids, full)])
    np.savez_compressed(out / "trellis-errors.npz", short=short, short_ids=ids, full=full, full_ids=full_ids)
    result = dict(stage=stage, diagnostics=diag, winners=winners)
    write_json(out / "selection.json", result)
    print(f"28{stage}: best selection {winners[0]['selection']}", flush=True)
    return result


def confirmation(args, selections):
    out = args.out / "confirmation"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        return
    # Candidates are fixed using only selection data. All finalist results exposed.
    candidates = [(f"28{s['stage']}-rank{j+1}", program_of(r))
                  for s in selections for j, r in enumerate(s["winners"])]
    refs = references()
    p = refs["qtip-3inst"]
    rms = float(np.sqrt(np.mean(execute(p, STATES).astype(np.float64)**2)))
    refs["qtip-3inst-normalized"] = Program((*p.ops, Op("FDIV", ("r4", rms))), "qtip-3inst-normalized")
    del refs["qtip-3inst"]
    candidates.extend(refs.items())
    maps = np.stack([execute(p, STATES) for _, p in candidates])
    target = np.random.default_rng(args.holdout_seed).standard_normal((args.holdout_vectors, 256)).astype(np.float32)
    print(f"fresh confirmation: {len(candidates)} maps x {len(target)} vectors", flush=True)
    errors, elapsed, _ = evaluate(maps, target, args.batch)
    ref_index = [name for name, _ in candidates].index("qtip-1mad")
    summary = []
    for i, (name, p) in enumerate(candidates):
        paired = errors[i] - errors[ref_index]
        row = dict(name=name, key=p.key, **summarize(errors[i]), grammar_ops=len(p.ops),
                   paired_minus_1mad=summarize(paired),
                   competitive=bool(summarize(errors[i])["mse"] + summarize(errors[i])["ci95_halfwidth"] < .070),
                   program=p.to_dict())
        summary.append(row)
        print(name, row["mse"], "+/-", row["ci95_halfwidth"], flush=True)
    write_json(out / "summary.json", dict(results=summary, elapsed_s=elapsed,
        success_rule="upper normal 95% CI below 0.070 on independent holdout; no selection on holdout",
        hardware_gate=bool(any(r["competitive"] and r["name"].startswith("28") for r in summary))))
    write_csv(out / "vectors.csv", [dict(name=name, vector=j, mse=float(mse))
              for (name, _), es in zip(candidates, errors) for j, mse in enumerate(es)])
    np.savez_compressed(out / "errors.npz", errors=errors, targets=target)
    write_json(out / "programs.json", {name:p.to_dict() for name,p in candidates})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stages", default="abc")
    parser.add_argument("--candidates", type=int, default=100000)
    parser.add_argument("--calibration", type=int, default=512)
    parser.add_argument("--calibration-vectors", type=int, default=16)
    parser.add_argument("--shortlist", type=int, default=1000)
    parser.add_argument("--short-vectors", type=int, default=8)
    parser.add_argument("--reject-audit", type=int, default=128)
    parser.add_argument("--full-candidates", type=int, default=100)
    parser.add_argument("--selection-vectors", type=int, default=64)
    parser.add_argument("--finalists", type=int, default=3)
    parser.add_argument("--holdout-vectors", type=int, default=2048)
    parser.add_argument("--holdout-seed", type=int, default=SEEDS["holdout"])
    parser.add_argument("--legacy-screening", action="store_true",
                        help="reproduce the diagnosed unbounded pilot regression and top-only policy")
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    if not (args.out / "validation/reference-summary.json").exists():
        raise RuntimeError("run Experiment 27 validation first")
    validation = json.loads((args.out / "validation/reference-summary.json").read_text())
    if not validation["achieved"]:
        raise RuntimeError("reference gate failed")
    manifest(args.out, args, "running")
    stats = Statistics()
    model = screening_calibration(args, stats)
    selections = []
    for stage in args.stages:
        records = population(args, stage, stats, model)
        selections.append(stage_search(args, stage, records))
        manifest(args.out, args, f"stage-{stage}-selection-complete")
    confirmation(args, selections)
    manifest(args.out, args, "search-complete")


if __name__ == "__main__":
    main()
