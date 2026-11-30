"""Small equal-call search-policy pilot; five paired seeds, frozen grammar and data."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch

from experiments.structure.fast_trellis import quantize
from experiments.structure.study import dump
from experiments.synthesis.computational import Program, execute, standardize
from experiments.synthesis.trellis_search import Statistics, family_program, random_program, mutate, heuristic
from experiments.global_rate.common import OUT


STATES = np.arange(65536, dtype=np.uint32)
ARMS = ("independent-random", "family-stratified", "guided-screen", "dp-evolution")


@torch.no_grad()
def score(program, data):
    values = execute(program, STATES)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite map")
    mapping = torch.from_numpy(values).cuda()
    target = torch.from_numpy(data).cuda()
    decoded, _ = quantize(target, mapping)
    return ((decoded-target).double().square().mean(1)).cpu().numpy()


def run(out, accepted=2000, short_count=256, full_count=32):
    dest = out/"search"
    dest.mkdir(parents=True, exist_ok=True)
    plan = dict(status="frozen-before-policy-scoring", paired_seeds=[313201,313202,313203,313204,313205],
        grammar="existing typed arithmetic DAG and eight family templates; common accepted random proposal pool from E28B/C, excluding evolved records; .5 family/.5 general DAG pool selection",
        normalization="exact all65536state centering/scaling serialized as FP32 literals", accepted_candidates=accepted,
        short_calls=short_count, short_vectors=8, short_length=64, full_calls=full_count, full_vectors=128, full_length=256,
        confirmation_vectors=256, full_confirmation_calls=1, threshold=.070, exploration_fraction=.20,
        pilot="2000 accepted vs proposed example10000: bounded secondary pilot; limited power explicitly reported", cap_seconds=3600,
        data="fresh shared short/selection and disjoint final confirmation by paired seed", target_scale="none", encoder="verified fused two-pass midpoint heuristic, not exact circular optimum",
        selection="minimum weight-only selection score; no confirmation tuning", tier="equal short/full calls; wall cap additionally reported")
    dump(dest/"frozen-plan.json",plan)
    start=time.perf_counter()
    stats=Statistics()
    pools={}
    pool_root=Path("results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen")
    for stage in ("b","c"):
        pool=[]
        with gzip.open(pool_root/f"search-{stage}/population.jsonl.gz","rt") as handle:
            for line in handle:
                r=json.loads(line)
                if r["origin"]=="random":
                    pool.append(dict(program=r["program"],index=r["index"],origin=r["origin"]))
                if len(pool)>=20000:break
        if len(pool)<accepted:raise ValueError("insufficient accepted random proposal pool")
        pools[stage]=pool
    dump(dest/"proposal-pool.json",dict(counts={s:len(v) for s,v in pools.items()},
         scope="first20000 accepted random records of each immutable E28B/C population; no old DP scores or evolved records used; fresh selection/confirmation targets",
         prior_population_sha256={s:hashlib.sha256((pool_root/f"search-{s}/population.jsonl.gz").read_bytes()).hexdigest() for s in pools}))
    summaries=[]
    for seed in plan["paired_seeds"]:
        short=np.random.default_rng(seed+100).normal(size=(8,64)).astype(np.float32)
        selection=np.random.default_rng(seed+200).normal(size=(128,256)).astype(np.float32)
        confirmation=np.random.default_rng(seed+300).normal(size=(256,256)).astype(np.float32)
        for arm in ARMS:
            path=dest/f"{seed}-{arm}.json"
            if path.exists():
                summaries.append(json.loads(path.read_text()))
                continue
            arm_start=time.perf_counter()
            cpu_before=resource.getrusage(resource.RUSAGE_SELF)
            rng=np.random.default_rng(seed)
            population=[]
            attempts=0
            while len(population)<accepted:
                attempts+=1
                try:
                    if arm=="guided-screen" and len(population)>=accepted//2 and rng.random()<.8:
                        elite=sorted(population,key=lambda p:p["screen"])[:32]
                        raw=mutate(elite[int(rng.integers(len(elite)))]["program"],rng)
                    else:
                        stage="b" if rng.random()<.5 else "c"
                        raw=Program.from_dict(pools[stage][int(rng.integers(len(pools[stage])))] ["program"])
                    p=standardize(raw)
                    if p is None:
                        continue
                    measure=stats.measure(p)
                    if measure is None:
                        continue
                    population.append(dict(program=p,screen=heuristic(measure[1]),family=p.label))
                except (ValueError,FloatingPointError,OverflowError):
                    continue
            if arm=="family-stratified":
                families=sorted(set(p["family"] for p in population))
                family_pools={f:list(np.flatnonzero([p["family"]==f for p in population])) for f in families}
                for pool in family_pools.values(): rng.shuffle(pool)
                ids=[]
                while len(ids)<short_count:
                    for f in families:
                        if family_pools[f]: ids.append(family_pools[f].pop())
                        if len(ids)==short_count: break
            elif arm=="guided-screen":
                count=int(short_count*.8)
                ranked=np.argsort([p["screen"] for p in population],kind="stable")
                ids=list(ranked[:count])+list(rng.choice(ranked[count:],short_count-count,replace=False))
            else:
                ids=list(rng.choice(len(population),short_count,replace=False))
            trajectories=[]
            candidates=[]
            mutation_proposals=0
            mutation_accepted=0
            generation_seconds=time.perf_counter()-arm_start
            short_start=time.perf_counter()
            for j,index in enumerate(ids):
                origin="pool"
                if arm=="dp-evolution" and j>=short_count//2 and rng.random()>=.2:
                    mutation_proposals+=1
                    parents=sorted(candidates,key=lambda c:c["short_mean"])[:8]
                    p=standardize(mutate(parents[int(rng.integers(len(parents)))]["program"],rng))
                    if p is None:
                        p=population[index]["program"]
                    else:
                        mutation_accepted+=1
                        origin="dp-mutation"
                else:
                    p=population[index]["program"]
                errors=score(p,short)
                entry=dict(program=p,short_mean=float(errors.mean()),family=p.label,short_errors=errors.tolist(),
                    origin=origin,proposal_pool_index=int(index) if origin=="pool" else None)
                candidates.append(entry)
                trajectories.append(dict(call=j+1,best_short=min(c["short_mean"] for c in candidates),elapsed_seconds=time.perf_counter()-arm_start))
            short_artifact=dest/"short-scores"/f"{seed}-{arm}.json"
            dump(short_artifact,[dict(c,program=c["program"].to_dict()) for c in candidates])
            selected=sorted(candidates,key=lambda c:c["short_mean"])[:full_count]
            short_seconds=time.perf_counter()-short_start
            full_start=time.perf_counter()
            full_trajectory=[]
            for c in selected:
                errors=score(c["program"],selection)
                c["selection_errors"]=errors.tolist()
                c["selection_mean"]=float(errors.mean())
                values=execute(c["program"],STATES)
                c["map_sha256"]=hashlib.sha256(values.tobytes()).hexdigest()
                centered=(values.astype(np.float64)-values.mean(dtype=np.float64))/values.std(dtype=np.float64)
                c["normalized_sign_symmetry_hash"]=min(hashlib.sha256(v.astype(np.float16).tobytes()).hexdigest() for v in (centered,-centered))
                full_trajectory.append(dict(call=len(full_trajectory)+1,score=c["selection_mean"],
                    best=min([p["score"] for p in full_trajectory]+[c["selection_mean"]]),elapsed_seconds=time.perf_counter()-arm_start))
            full_seconds=time.perf_counter()-full_start
            winner=min(selected,key=lambda c:c["selection_mean"])
            final=score(winner["program"],confirmation)
            from experiments.global_rate.hardware import compile_map,save_kernel
            module=compile_map(winner["program"],Path("runs/e32g-35/generated"))
            state_t=torch.from_numpy(STATES.astype(np.uint16)).cuda()
            output_t=torch.empty(65536,device="cuda")
            kernel=module.map_states[(256,)](state_t,output_t,65536,256,enable_fp_fusion=False)
            np.testing.assert_array_equal(output_t.cpu().numpy(),execute(winner["program"],STATES))
            resources=save_kernel(kernel,dest/f"{seed}-{arm}-winner")
            audit_ids=list(rng.choice(len(population),min(16,len(population)),replace=False))
            result=dict(seed=seed,arm=arm,accepted=accepted,attempts=attempts,short_calls=short_count,full_calls=full_count,
                elapsed_seconds=time.perf_counter()-arm_start,trajectories=trajectories,
                cpu_seconds=(resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime)-(cpu_before.ru_utime+cpu_before.ru_stime),
                generation_seconds=generation_seconds,short_scoring_seconds=short_seconds,full_scoring_seconds=full_seconds,
                extra_mutation_proposals=mutation_proposals,extra_accepted_mutations=mutation_accepted,
                short_score_artifact=str(short_artifact.relative_to(out)),
                full_trajectory=full_trajectory,time_to_first_selection_threshold=next((p["elapsed_seconds"] for p in full_trajectory if p["score"]<=.070),None),
                selected=[dict(c,program=c["program"].to_dict()) for c in selected],
                winner=winner["program"].to_dict(),confirmation_errors=final,confirmation_mean=float(final.mean()),
                confirmation_mean_ci95=[float(final.mean()-1.96*final.std(ddof=1)/np.sqrt(len(final))),float(final.mean()+1.96*final.std(ddof=1)/np.sqrt(len(final)))],
                success=bool(final.mean()<=.070),unique_final_maps=len(set(c["map_sha256"] for c in selected)),
                normalized_fp16_sign_symmetry_classes=len(set(c["normalized_sign_symmetry_hash"] for c in selected)),
                compiled_winner=resources,compiled_allstate_parity="PASS65536states",logical_ops=len(winner["program"].ops),
                equivalence_scope="all-state exactFP32 and separately rounded standardized +/- output; not exhaustive state-graph automorphism classification",
                candidate_families={f:sum(c["family"]==f for c in candidates) for f in set(c["family"] for c in candidates)},
                reject_audit="guided includes20% uniform remainder in short-DP calls; all their scores retained", actual_evolution_note="up to128 later short slots propose mutations with80% probability; actual extra proposals/acceptances counted and scored origins retained;2000 is the base pool, not total mutation work; no equal-total-proposal or wall-time claim")
            dump(path,result)
            with gzip.open(dest/f"{seed}-{arm}-population.jsonl.gz","wt") as handle:
                for c in population:
                    handle.write(json.dumps(dict(c,program=c["program"].to_dict()))+"\n")
            summaries.append(result)
            print("SEARCH",seed,arm,result["confirmation_mean"],result["elapsed_seconds"],flush=True)
            if time.perf_counter()-start>3600:
                dump(dest/"summary.json",dict(status="INCONCLUSIVE",reason="onehour cap",results=summaries))
                return
    summary=[]
    for arm in ARMS:
        rows=[r for r in summaries if r["arm"]==arm]
        summary.append(dict(arm=arm,seeds=len(rows),confirmation_means=[r["confirmation_mean"] for r in rows],
                            mean_confirmation=float(np.mean([r["confirmation_mean"] for r in rows])),successes=sum(r["success"] for r in rows),
                            total_seconds=sum(r["elapsed_seconds"] for r in rows)))
    paired=[]
    for arm in ARMS[1:]:
        differences=[]
        for seed in plan["paired_seeds"]:
            a=next(r for r in summaries if r["seed"]==seed and r["arm"]==arm)
            b=next(r for r in summaries if r["seed"]==seed and r["arm"]==ARMS[0])
            differences.append(a["confirmation_mean"]-b["confirmation_mean"])
        means=np.random.default_rng(313299).choice(differences,(5000,5),replace=True).mean(1)
        paired.append(dict(arm=arm,reference=ARMS[0],paired_seed_differences=differences,mean_difference=float(np.mean(differences)),
                           descriptive_search_seed_bootstrap_ci95=np.quantile(means,[.025,.975])))
    dump(dest/"summary.json",dict(status="COMPLETE",results=summary,seconds=time.perf_counter()-start,
         paired_policy_comparisons=paired,budget="same accepted proposal pool and short/fullDPcall counts; actual wall and CPU costs separately retained, not an equal-wall-time superiority claim",
         caveat="five search seeds, distinct from256 fixed-map vector samples; this small pilot cannot establish policy superiority from near ties"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    torch.set_num_threads(2)
    run(args.out)
