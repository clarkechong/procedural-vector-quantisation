"""Conditional bounded F-cost probe:20 verified maps, no grammar expansion."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
import triton

from experiments.global_rate.common import OUT, manifest
from experiments.global_rate.hardware import compile_map, cpu_states, launch, event_block, graph_function, save_kernel,optimized_program,numerical_programs
from experiments.global_rate.search import score
from experiments.synthesis.computational import Program, byte_mad, standardize, execute, references
from experiments.structure.study import dump
from experiments.structure import codecs as old
from experiments.global_rate.study import grid
from experiments.global_rate.common import load, record


def run(out):
    dest=out/"hardware/map-search"
    dest.mkdir(parents=True,exist_ok=True)
    decision=json.loads((out/"decision.json").read_text())["e34"]
    if decision["map_cost_gate"]!="ELIGIBLE":
        dump(dest/"decision.json",dict(status="NOT RUN",reason="<10% stable cheap-map headroom in two tuned configurations"))
        return
    # ISA/resource corroboration: target mapping instructions remain in actual
    # fused kernels, and matched D5/D6 resource records are retained.
    asm=list((out/"hardware").glob("*D6-target*.amdgcn"))
    if not asm:
        dump(dest/"decision.json",dict(status="NOT RUN",reason="no ISA/resource corroboration"))
        return
    corroboration=[]
    for p in (out/"hardware").glob("*D6-target*.json"):
        if "-opt-D6-target" not in p.name:continue
        cheap=p.with_name(p.name.replace("D6-target","D5-cheap"))
        if not cheap.exists():continue
        a,b=json.loads(p.read_text()),json.loads(cheap.read_text())
        corroboration.append(dict(target=p.name,cheap=cheap.name,target_vector_instructions=a["vector_instruction_count"],
            cheap_vector_instructions=b["vector_instruction_count"],target_vgpr=a["vgpr"],cheap_vgpr=b["vgpr"],
            supports_map_resource_difference=a["vector_instruction_count"]>b["vector_instruction_count"] or a["vgpr"]>b["vgpr"]))
    dump(dest/"resource-corroboration.json",corroboration)
    if not any(r["supports_map_resource_difference"] for r in corroboration):
        dump(dest/"decision.json",dict(status="NOT RUN",reason="timing headroom lacks independent ISA/resource corroboration"))
        return
    prior=Path("results/e27-30-generator-synthesis/mi300x-20261129-corrected-screen/confirmation/programs.json")
    programs={n:Program.from_dict(p) for n,p in json.loads(prior.read_text()).items()}
    programs["qtip-3inst-rms-normalized"]=numerical_programs(out)["3inst-normalized"]
    rng=np.random.default_rng(343460)
    while len(programs)<20:
        p=standardize(byte_mad(int(rng.integers(2**32)),int(rng.integers(2**32)),"random-affine"))
        if p is not None:programs[f"random-{len(programs)}"]=p
    programs=dict(list(programs.items())[:20])
    programs={name:optimized_program(p) for name,p in programs.items()}
    dump(dest/"frozen-plan.json",dict(programs={n:p.to_dict() for n,p in programs.items()},selection_seed=343461,confirmation_seed=343462,
         gaussian_vectors=256,confirmation_vectors=512,threshold_upper95=.070,paired_noninferiority_margin=.001,
         tuning="same frozen E/layout launch configurations; verified fast effectiveIR; no new extensive search",gate=decision["map_cost_gate"],
         sources="prior finalists plus independent random affine maps; no claim of new dependency topology"))
    selection=np.random.default_rng(343461).normal(size=(256,256)).astype(np.float32)
    confirm=np.random.default_rng(343462).normal(size=(512,256)).astype(np.float32)
    states=np.arange(65536,dtype=np.uint32)
    states_t=torch.from_numpy(states.astype(np.uint16)).cuda()
    mapped=torch.empty(65536,device="cuda")
    rows=[]
    for name,p in programs.items():
        module=compile_map(p,Path("runs/e32g-35/generated"),optimized=True)
        kernel=module.map_states[(256,)](states_t,mapped,65536,256,enable_fp_fusion=False)
        expected=execute(p,states)
        np.testing.assert_array_equal(mapped.cpu().numpy(),expected)
        resources=save_kernel(kernel,dest/(name+"-mapping"))
        errors=score(p,selection)
        ci=[float(errors.mean()-1.96*errors.std(ddof=1)/16),float(errors.mean()+1.96*errors.std(ddof=1)/16)]
        rows.append(dict(name=name,program=p.to_dict(),gaussian_mean=float(errors.mean()),ci95=ci,quality_pass=ci[1]<=.070,resources=resources,
                         allstate_sha256=hashlib.sha256(expected.tobytes()).hexdigest()))
    # Whole-kernel measured headroom, no op-count surrogate. Development square
    # only chooses the finalist; native rectangular workload is held out.
    frozen_configs=json.loads((out/"hardware/frozen-configs.json").read_text())
    config=frozen_configs["1mad-opt-m1"]
    n=k=4096
    count=n*k
    packed=np.random.default_rng(343463).integers(0,256,count//4,dtype=np.uint8)
    p_t=torch.from_numpy(packed).cuda()
    s_t=torch.from_numpy(cpu_states(packed,count)).cuda()
    scale=torch.full((count//256,),.01,device="cuda",dtype=torch.float16)
    dummy=torch.empty((n,k),device="cuda",dtype=torch.float16)
    x=torch.randn((k,1),device="cuda",dtype=torch.float16)*.3
    partial=torch.empty((32,n,1),device="cuda")
    output=torch.empty((n,1),device="cuda",dtype=torch.float16)
    for row in rows:
        if not row["quality_pass"] and not row["name"].startswith("qtip-"):continue
        p=Program.from_dict(row["program"])
        module=compile_map(p,Path("runs/e32g-35/generated"),optimized=True)
        fn=launch(module,(p_t,s_t,dummy,scale,x,partial,output),(n,k,1),config,6,True)
        kernel=fn()
        resources=save_kernel(kernel,dest/(row["name"]+"-fused"))
        graph,logical=graph_function(fn,16)
        times=[event_block(graph,64)["event_us"]/logical for _ in range(5)]
        row.update(fused_times_us=times,fused_median_us=float(np.median(times)),fused_resources=resources)
        if row["name"].startswith("qtip-"):
            anchor="1mad-opt" if row["name"]=="qtip-1mad" else "3inst-normalized-opt"
            anchor_config=frozen_configs[f"{anchor}-m1"]
            anchor_fn=launch(module,(p_t,s_t,dummy,scale,x,partial,output),(n,k,1),anchor_config,6,True)
            anchor_kernel=anchor_fn()
            save_kernel(anchor_kernel,dest/(row["name"]+"-tuned-reference"))
            anchor_graph,anchor_logical=graph_function(anchor_fn,16)
            anchor_times=[event_block(anchor_graph,64)["event_us"]/anchor_logical for _ in range(5)]
            if np.median(anchor_times)<row["fused_median_us"]:
                row.update(reference_config_key=anchor,reference_median_us=float(np.median(anchor_times)))
            else:row.update(reference_config_key="1mad-opt",reference_median_us=row["fused_median_us"])
            row["tuned_reference_times_us"]=anchor_times
    eligible=[r for r in rows if "fused_median_us" in r and r["quality_pass"]]
    winner=min(eligible,key=lambda r:r["fused_median_us"]) if eligible else None
    if winner:
        errors=score(Program.from_dict(winner["program"]),confirm)
        winner["confirmation_gaussian_mean"]=float(errors.mean())
        margin=1.96*errors.std(ddof=1)/np.sqrt(len(errors))
        winner["confirmation_gaussian_ci95"]=[float(errors.mean()-margin),float(errors.mean()+margin)]
        winner["confirmation_quality_pass"]=bool(errors.mean()+margin<=.070)
        w=load("smollm2",0,"o_proj")
        raw=old.trellis(w,winner["program"],multipliers=grid(out))
        real=record(out,dict(id="smollm2-l00-o-proj-hardware-finalist",source="original",seed=0),"map-finalist",raw,w)
        winner["real_weight"]=real
    reference_rows=[r for r in rows if r["name"].startswith("qtip-") and "fused_median_us" in r]
    ref=min(reference_rows,key=lambda r:r["reference_median_us"]) if reference_rows else None
    dev_gain=(ref["reference_median_us"]-winner["fused_median_us"])/ref["reference_median_us"] if ref and winner else None
    heldout=[]
    # No held-out timing escalation for a slower/tied development candidate.
    if winner and ref and winner["confirmation_quality_pass"] and dev_gain>=.10 and not winner["name"].startswith("qtip-"):
        chosen={winner["name"]:Program.from_dict(winner["program"]),ref["name"]:Program.from_dict(ref["program"])}
        launch_configs=json.loads((out/"hardware/frozen-configs.json").read_text())
        for n,k in ((11008,4096),(4096,11008)):
            count=n*k
            ring=math.ceil(1024**3/(count//4))
            payload=torch.randint(0,256,(ring,count//4),device="cuda",dtype=torch.uint8)
            scale=torch.full((count//256,),.01,device="cuda",dtype=torch.float16)
            dummy=torch.empty(1,device="cuda",dtype=torch.uint16)
            for batch in (1,4):
                x=torch.randn((k,batch),device="cuda",dtype=torch.float16)*.3
                partial=torch.empty((32,n,batch),device="cuda")
                output=torch.empty((n,batch),device="cuda",dtype=torch.float16)
                functions={}
                function_configs={}
                for name,program in chosen.items():
                    config_key=ref["reference_config_key"] if name==ref["name"] else "1mad-opt"
                    cfg=launch_configs[f"{config_key}-m{batch}"]
                    module=compile_map(program,Path("runs/e32g-35/generated"),optimized=True)
                    fns=[launch(module,(payload[i],dummy,dummy,scale,x,partial,output),(n,k,batch),cfg,6,True) for i in range(ring)]
                    for fn in fns:fn()
                    def sweep(fns=fns):
                        for fn in fns:fn()
                    graph,_=graph_function(sweep,1)
                    functions[name]=graph
                    function_configs[name]=cfg
                for block in range(5):
                    names=list(functions)
                    random.Random(343470+block).shuffle(names)
                    for name in names:
                        t=event_block(functions[name],4)
                        heldout.append(dict(name=name,n=n,k=k,m=batch,block=block,cache="distinct>=1GiBpacked-ring",event_us=t["event_us"]/ring,config=function_configs[name]))
                dump(dest/"heldout-timing.json",heldout)
            del payload
    comparisons=[]
    for n,k,batch in sorted({(r["n"],r["k"],r["m"]) for r in heldout}):
        a={r["block"]:r["event_us"] for r in heldout if (r["n"],r["k"],r["m"])==(n,k,batch) and r["name"]==winner["name"]}
        b={r["block"]:r["event_us"] for r in heldout if (r["n"],r["k"],r["m"])==(n,k,batch) and r["name"]==ref["name"]}
        gains=np.array([(b[i]-a[i])/b[i] for i in sorted(a.keys()&b.keys())])
        means=np.random.default_rng(343471).choice(gains,(5000,len(gains)),replace=True).mean(1)
        ci=np.quantile(means,[.025,.975])
        comparisons.append(dict(n=n,k=k,m=batch,gain=float(gains.mean()),paired_block_ci95=ci,passes=bool(ci[0]>=.10)))
    speed_gate=bool(len([r for r in comparisons if r["m"]==1 and r["passes"]])>=2)
    dump(dest/"decision.json",dict(status="COMPLETE",rows=rows,winner=winner,
        development_reference=ref["name"] if ref else None,development_relative_gain=dev_gain,heldout=comparisons,
        baseline_policy="new maps use one common frozen config; QTIP also retains its previously tuned config, taking faster measured reference; no weak common-config-only reference or new tuning budget",
        generator_speed_gate="PASS" if speed_gate else "FAIL",heldout_status="COMPLETE" if heldout else "NOT RUN: no>=10% development map advantage",
        conclusion="bounded map probe; Gaussian/real-weight/functional margins and bytes still apply; a speed-only result is not a full quality/deployment claim",
        runtime="no broad expansion;20maps total"))


def complete_references(out):
    """Keep the pre-functional finalist fixed; repair missing reference timing."""
    dest=out/"hardware/map-search"
    previous=json.loads((dest/"decision.json").read_text())
    archive=dest/"attempt1-no-reference.json"
    if not archive.exists():dump(archive,previous)
    winner=previous["winner"]
    references=[r for r in previous["rows"] if r["name"].startswith("qtip-")]
    frozen=json.loads((out/"hardware/frozen-configs.json").read_text())
    cases=[("frozen-winner",winner,"1mad-opt")]
    for row in references:
        own="1mad-opt" if row["name"]=="qtip-1mad" else "3inst-normalized-opt"
        for anchor in sorted({"1mad-opt",own}):cases.append((row["name"]+"-"+anchor,row,anchor))
    target=dest/"reference-completion"
    target.mkdir(exist_ok=True)
    dump(target/"frozen-plan.json",dict(winner=winner["name"],cases=[dict(label=n,map=r["name"],config_key=c) for n,r,c in cases],
        reason="candidate-only absolute Gaussian cutoff incorrectly excluded QTIP timing; finalist remains frozen before functional scoring; reference timing never depends on its candidate eligibility",
        packed_seed=343463,activation_seed=343493,blocks=5,block_seed=343494,threshold=.10))
    n=k=4096
    count=n*k
    packed=np.random.default_rng(343463).integers(0,256,count//4,dtype=np.uint8)
    states=cpu_states(packed,count)
    p_t=torch.from_numpy(packed).cuda()
    s_t=torch.from_numpy(states).cuda()
    scale=torch.full((count//256,),.01,device="cuda",dtype=torch.float16)
    dummy=torch.empty(1,device="cuda",dtype=torch.float16)
    gen=torch.Generator(device="cuda").manual_seed(343493)
    x=torch.randn((k,1),device="cuda",dtype=torch.float16,generator=gen)*.3
    partial=torch.empty((32,n,1),device="cuda")
    output=torch.empty((n,1),device="cuda",dtype=torch.float16)
    functions={}
    for label,row,anchor in cases:
        program=Program.from_dict(row["program"])
        module=compile_map(program,Path("runs/e32g-35/generated"),optimized=True)
        fn=launch(module,(p_t,s_t,dummy,scale,x,partial,output),(n,k,1),frozen[anchor+"-m1"],6,True)
        kernel=fn()
        weights=(execute(program,states[:32*k].astype(np.uint32))*np.float32(np.float16(.01))).astype(np.float16).reshape(32,k)
        expected=weights.astype(np.float64)@x.cpu().numpy().astype(np.float64)
        np.testing.assert_allclose(output[:32].cpu().numpy(),expected,atol=.02,rtol=.005)
        save_kernel(kernel,target/label)
        functions[label]=graph_function(fn,16)
    rows=[]
    for block in range(5):
        order=list(functions)
        random.Random(343494+block).shuffle(order)
        for label in order:
            fn,logical=functions[label]
            probe=event_block(fn,4)
            repeats=max(4,min(2048,int(120000/max(probe["event_us"],1))))
            t=event_block(fn,repeats)
            rows.append(dict(label=label,block=block,event_us=t["event_us"]/logical))
    dump(target/"timings.json",rows)
    chosen=min((label for label in functions if label!="frozen-winner"),key=lambda label:np.median([r["event_us"] for r in rows if r["label"]==label]))
    gains=[]
    for block in range(5):
        a=next(r["event_us"] for r in rows if r["block"]==block and r["label"]=="frozen-winner")
        b=min(r["event_us"] for r in rows if r["block"]==block and r["label"]!="frozen-winner")
        gains.append((b-a)/b)
    ci=np.quantile(np.random.default_rng(343495).choice(gains,(5000,5),replace=True).mean(1),[.025,.975])
    gain=float(np.mean(gains))
    previous.update(development_reference=chosen,development_relative_gain=gain,development_paired_block_ci95=ci,
        reference_completion=dict(status="PASS",frozen_winner=winner["name"],artifact=str((target/"timings.json").relative_to(out)),
            baseline="faster measured QTIP common/prior-tuned config perblock; conservative reference envelope; references timed regardless of candidate eligibility"))
    if gain>=.10:
        previous.update(status="IN PROGRESS",heldout_status="REQUIRED: repaired comparison qualifies frozen finalist")
        dump(dest/"decision.json",previous)
        raise RuntimeError("frozen finalist now needs preregistered held-out timing")
    previous.update(status="COMPLETE",generator_speed_gate="FAIL",heldout_status="NOT RUN: frozen finalist below10% development gain versus measured tuned QTIP")
    dump(dest/"decision.json",previous)
    print("REFERENCE COMPLETION",winner["name"],chosen,"relative gain",gain,"CI",ci,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--complete-references",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    (complete_references if a.complete_references else run)(a.out)
