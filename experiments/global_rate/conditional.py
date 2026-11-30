"""Explicit branch decisions and frozen, gated confirmation execution."""

import json
import math
from pathlib import Path

import numpy as np

from experiments.global_rate import codecs
from experiments.global_rate.common import SEEDS, load, manifest, record
from experiments.global_rate.study import global_matrix, grid, factor_diagnostics, encode_global
from experiments.structure.sources import counterfactual
from experiments.structure.study import dump


def global_confirmation(out):
    pilot=json.loads((out/"rd/global-pilot.json").read_text())
    if pilot["status"]!="PASS":
        dump(out/"rd/global-confirmation.json",dict(status="NOT RUN",reason="development pilot failed structural continuation gate; not a replicated confirmation null"))
        return
    # Same weight-only bounded rank-selection algorithm is already preregistered.
    results=[]
    for context in manifest(out)["confirmation"]:
        x=load(context["model"],context["layer"])
        original=global_matrix(out,dict(context,source="original",seed=0),x)
        controls=[]
        for seed in SEEDS:
            y,_=counterfactual(x,"global",seed)
            controls.append(global_matrix(out,dict(context,source="global",seed=seed),y,short=True,frozen_rule=original["best"]))
        interaction=(original["baseline"]["nmse"]-original["best"]["nmse"])-np.mean([r["baseline"]["nmse"]-r["best"]["nmse"] for r in controls])
        results.append(dict(context=context,original=original,controls=controls,interaction=float(interaction)))
        dump(out/"rd/global-confirmation-progress.json",results)
    cohorts=[]
    for model in ("smollm2","llama2"):
        rows=[r for r in results if r["context"]["model"]==model]
        gains=[r["original"]["relative_gain"] for r in rows]
        cohorts.append(dict(model=model,median_gain=float(np.median(gains)),positive=sum(g>0 for g in gains),layers=len(rows),
                            interaction=float(np.mean([r["interaction"] for r in rows])),rate_matched=all(r["original"]["rate_matched"] for r in rows)))
    passes=all(r["median_gain"]>=.10 and r["positive"]>r["layers"]/2 and r["interaction"]>0 and r["rate_matched"] for r in cohorts)
    dump(out/"rd/global-confirmation.json",dict(status="PASS" if passes else "FAIL",cohorts=cohorts,results=results))


def rate_source(out,context,x,cap,rule,label):
    budget=math.floor(cap*x.size/8)
    local=[]
    choices=[("scalar","scalar")]+[("trellis",n) for n in ("1mad","3inst-raw","3inst-normalized","e28b")]
    for kind,name in choices:
        bank=codecs.Bank(x,kind,manifest(out)["frozen_maps"].get(name,"1mad"),grid(out),max_bits=3)
        raw,allocation=bank.mixed(budget)
        local.append(record(out,context,f"{label}-rate{cap}-{name}",raw,x,allocation=allocation))
    if cap<=1.10:
        from experiments.global_rate.vq_rate import encode
        raw,allocation=encode(x,budget)
        local.append(record(out,context,f"{label}-rate{cap}-mixed-vq",raw,x,allocation=allocation))
    baseline=min(local,key=lambda r:r["nmse"])
    _,diag=factor_diagnostics(out,context,x)
    factor=next(p for p in diag["points"] if p["rank"]==rule["rank"] and p["precision"]==rule["precision"])
    target=min(budget,math.floor((baseline["total_bpw"]+min(.012,.01*cap))*x.size/8))
    candidate=encode_global(out,context,x,factor,target,f"{label}-rate{cap}-global",kind=rule.get("residual_kind","trellis"))
    return dict(baseline=baseline,best=candidate,relative_gain=(baseline["nmse"]-candidate["nmse"])/baseline["nmse"],
                rate_matched=abs(baseline["total_bpw"]-candidate["total_bpw"])<=min(.02,.02*cap))


def rate_confirmation(out):
    pilot=json.loads((out/"rd/rates.json").read_text())
    contenders=[]
    # Select rate by development only. No new grammar, candidates or factor retune.
    for cap in (.60,1.10,2.10,3.10):
        rows=[r for r in pilot["results"] if r["cap"]==cap]
        if len(rows)==2 and all(r.get("relative_gain") is not None and r["relative_gain"]>=.10 and r["rate_matched"] for r in rows):
            # A positive screen must survive the full fixed-map comparator.
            # A negative against any feasible local point cannot become a win
            # when an unmeasured stronger local method is added.
            for r in rows:
                model=r["matrix"].split("-l")[0]
                context=next(c for c in manifest(out)["development"] if c["id"]==r["matrix"])
                x=load(model,context["layer"])
                guard=[]
                for name in ("1mad","3inst-raw","3inst-normalized"):
                    bank=codecs.Bank(x,"trellis",manifest(out)["frozen_maps"][name],grid(out),max_bits=3)
                    raw,allocation=bank.mixed(math.floor(cap*x.size/8))
                    guard.append(record(out,dict(context,source="original",seed=0),f"strong-local-guard-{cap}-{name}",raw,x,allocation=allocation))
                    for bits,entry in bank.items.items():
                        if bits and len(entry["payload"])<=math.floor(cap*x.size/8):
                            guard.append(record(out,dict(context,source="original",seed=0),f"strong-local-guard-{cap}-{name}-fixed{bits}",entry["payload"],x))
                r["positive_screen_comparators"]=guard
                r["baseline"]=min([r["baseline"],*guard],key=lambda p:p["nmse"])
                r["relative_gain"]=(r["baseline"]["nmse"]-r["best"]["nmse"])/r["baseline"]["nmse"]
                r["rate_matched"]=abs(r["baseline"]["total_bpw"]-r["best"]["total_bpw"])<=min(.02,.02*cap)
            if all(r["relative_gain"]>=.10 and r["rate_matched"] for r in rows):
                contenders.append((min(r["relative_gain"] for r in rows),cap,rows))
    dump(out/"rd/rates-after-local-guard.json",pilot)
    if not contenders:
        dump(out/"rd/rate-confirmation.json",dict(status="NOT RUN",reason="no supporting cap has >=10% matched gain on both development models"))
        return
    _,cap,rows=max(contenders,key=lambda r:r[0])
    rules={r["matrix"].split("-l")[0]:dict(rank=r["best"]["rank"],precision=r["best"]["precision"],
            residual_kind="vq" if "vqresidual" in r["best"]["method"] else "trellis") for r in rows}
    dump(out/"rd/frozen-rate-confirmation.json",dict(cap=cap,rules=rules,selection="development minimax gain; no confirmation retune"))
    controls=[]
    for context in (manifest(out)["development"][0],manifest(out)["development"][-1]):
        x=load(context["model"],context["layer"])
        for seed in SEEDS:
            y,_=counterfactual(x,"global",seed)
            c=rate_source(out,dict(context,source="global",seed=seed),y,cap,rules[context["model"]],"rate-control")
            controls.append(dict(model=context["model"],**c))
    interactions=[]
    for r in rows:
        model=r["matrix"].split("-l")[0]
        gain=r["baseline"]["nmse"]-r["best"]["nmse"]
        ctrl=[c for c in controls if c["model"]==model]
        interactions.append(float(gain-np.mean([c["baseline"]["nmse"]-c["best"]["nmse"] for c in ctrl])))
    if not all(v>0 for v in interactions):
        dump(out/"rd/rate-confirmation.json",dict(status="NOT RUN",reason="supporting-rate shuffle interaction fails development gate",cap=cap,interactions=interactions,controls=controls))
        return
    results=[]
    for context in manifest(out)["confirmation"]:
        x=load(context["model"],context["layer"])
        r=rate_source(out,dict(context,source="original",seed=0),x,cap,rules[context["model"]],"rate-confirmation")
        results.append(dict(context=context,**r))
    passes=all(np.median([r["relative_gain"] for r in results if r["context"]["model"]==model])>=.10 for model in ("smollm2","llama2"))
    dump(out/"rd/rate-confirmation.json",dict(status="PASS" if passes else "FAIL",cap=cap,results=results,controls=controls,development_interactions=interactions))
