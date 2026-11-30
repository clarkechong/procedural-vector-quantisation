"""Achieved-point decisions, descriptive matrix statistics and standalone plots."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from experiments.global_rate.common import OUT
from experiments.structure.study import dump


def read(out,path,default=None):
    p=out/path
    return json.loads(p.read_text()) if p.exists() else default


def block_stats(rows):
    a=np.asarray([r["event_us"] for r in rows])
    if not len(a):return None
    return dict(blocks=len(a),median_us=float(np.median(a)),iqr_us=np.quantile(a,[.25,.75]),min_us=float(a.min()),max_us=float(a.max()))


def achieved_envelope(out,g,rates):
    """Union of already measured valid points, without re-encoding or retuning."""
    rows=[]
    originals={r["context"]["id"]:r for r in g.get("results",[])}
    for point in rates.get("results",[]):
        candidates=list(point.get("candidates",[]))
        previous=originals.get(point["matrix"])
        if previous:
            candidates.extend(previous.get("candidates",[]))
        baseline=point["baseline"]
        cap=point["cap"]
        tolerance=min(.02,.02*cap)
        feasible=[r for r in candidates if r["total_bpw"]<=cap]
        matched=[r for r in feasible if abs(r["total_bpw"]-baseline["total_bpw"])<=tolerance]
        best=min(matched,key=lambda r:r["nmse"]) if matched else None
        rows.append(dict(matrix=point["matrix"],cap=cap,baseline=baseline,best_matched=best,
            relative_gain=(baseline["nmse"]-best["nmse"])/baseline["nmse"] if best else None,
            valid_candidates=len(feasible),matched_candidates=len(matched),
            origin="union of completed G and H encodes; post-execution descriptive envelope, not a new sweep or replication"))
    result=dict(status=rates.get("status","NOT RUN"),results=rows,
        caveat="finite achieved encoder set; H budget skips remain unmeasured; original preregistered per-phase results are unchanged")
    dump(out/"rd/achieved-envelope.json",result)
    return result


def projection_summary(out,projection):
    rows=projection.get("results",[])
    cohorts=[]
    interactions=[]
    for model,layers in (("smollm2",[5,10,20,25]),("llama2",[1,16,30])):
        for method in ("rht16-1mad","dct16-1mad"):
            group=[r for r in rows if r["context"]["model"]==model and r["context"]["layer"] in layers
                   and r["context"]["projection"]=="o_proj" and r["context"]["source"]=="original"
                   and r["challenger"]["method"]==method]
            if group:cohorts.append(dict(model=model,method=method,layers=[r["context"]["layer"] for r in group],
                median_relative_gain=float(np.median([r["relative_gain"] for r in group])),
                above10_percent=sum(r["relative_gain"]>.10 for r in group),count=len(group),
                scope="locked exposed-checkpoint full-projection re-evaluation" if model=="smollm2" else "exploratory full original matrices; no Llama shuffle interaction"))
    for original in [r for r in rows if r["context"]["model"]=="smollm2" and r["context"]["projection"]=="o_proj" and r["context"]["source"]=="original"]:
        for control in ("global","within-row"):
            matched=[r for r in rows if r["context"]["id"]==original["context"]["id"] and r["context"]["source"]==control
                     and r["challenger"]["method"]==original["challenger"]["method"]]
            if matched:
                gain=lambda r:r["baseline"]["nmse"]-r["challenger"]["nmse"]
                interactions.append(dict(matrix=original["context"]["id"],method=original["challenger"]["method"],control=control,
                    seeds=[r["context"]["seed"] for r in matched],interaction=gain(original)-float(np.mean([gain(r) for r in matched]))))
    result=dict(status=projection.get("status","NOT RUN"),cohorts=cohorts,interactions=interactions,
        interpretation="weight-only descriptive replication; continuation requires repeated >10% weight or substantial reproducible functional gain; NLL/output calibration is separate")
    dump(out/"rd/projection-summary.json",result)
    return result


def hardware(out):
    from experiments.global_rate.counter_analysis import run as counters
    counter_analysis=counters(out)
    warm=read(out,"hardware/timings.json",[])
    cold=read(out,"hardware/streaming-timings.json",[])
    summaries=[]
    for cache,rows in (("warm-repeated",warm),("streaming-distinct-ring",cold)):
        shapes=sorted({(r["n"],r["k"],r["m"]) for r in rows})
        for n,k,m in shapes:
            subset=[r for r in rows if (r["n"],r["k"],r["m"])==(n,k,m)]
            variants=sorted(set((r.get("map",""),r["variant"]) for r in subset))
            for mapname,variant in variants:
                points=[r for r in subset if r["variant"]==variant and r.get("map","")==mapname]
                summaries.append(dict(cache=cache,n=n,k=k,m=m,map=mapname,variant=variant,**block_stats(points)))
    dump(out/"hardware/timing-summaries.json",summaries)
    resources=[]
    for p in sorted((out/"hardware").glob("*.amdgcn")):
        text=p.read_text()
        fields={}
        for field in ("vgpr_count","sgpr_count","agpr_count","group_segment_fixed_size","private_segment_fixed_size","wavefront_size"):
            match=re.search(r"\."+field+r":\s+(\d+)",text)
            fields[field]=int(match[1]) if match else None
        metadata=read(out,str(p.with_suffix(".json").relative_to(out)),{})
        resources.append(dict(kernel=p.stem,**fields,reported_triton_vgpr=metadata.get("vgpr"),
            spills=metadata.get("spills"),static_instruction_mnemonics=metadata.get("instruction_mnemonics"),
            interpretation="actual code-object metadata/static ISA; dynamic occupancy, active CUs, waits and utilization require counters"))
    dump(out/"hardware/resource-summaries.json",resources)
    # Paired by independently launched blocks, not by individual repeated kernels.
    paired=[]
    for cache,rows in (("warm",warm),("streaming",cold)):
        for n,k,m in sorted({(r["n"],r["k"],r["m"]) for r in rows}):
            for name in ("1mad","3inst-raw","3inst-normalized","e28b","1mad-opt","3inst-raw-opt","3inst-normalized-opt","e28b-opt"):
                def get(label):
                    return {r["block"]:r["event_us"] for r in rows if (r["n"],r["k"],r["m"])==(n,k,m)
                            and (r["variant"]==label if cache=="streaming" else r["variant"]==name+"-"+label)
                            and (r.get("map")==name if cache=="streaming" else True)}
                for label,reference in (("D6-target-words" if cache=="streaming" else "D6-target-words","vendor-dense"),
                                         ("D6-target" if cache=="streaming" else "D6-target-bytes","D5-cheap" if cache=="streaming" else "D5-cheap-bytes"),
                                         ("D6-target-words","D5-cheap-words"),
                                         ("D6-target-words","D6-target" if cache=="streaming" else "D6-target-bytes"),
                                         ("D0-dense-skeleton" if cache=="streaming" else "D0-dense-skeleton-bytes","vendor-dense"),
                                         ("D6-target-words","D3-prestates" if cache=="streaming" else "D3-prestates-bytes"),
                                         ("D6-target-words","D4-int2" if cache=="streaming" else "D4-int2-bytes")):
                    a,b=get(label),get(reference)
                    ids=sorted(a.keys()&b.keys())
                    if not ids:continue
                    # Fraction saved relative to reference, positive means challenger faster.
                    gains=np.array([(b[i]-a[i])/b[i] for i in ids])
                    rng=np.random.default_rng(343499)
                    bs=rng.choice(gains,(5000,len(gains)),replace=True).mean(1)
                    paired.append(dict(cache=cache,n=n,k=k,m=m,map=name,challenger=label,reference=reference,
                        relative_latency_gain=float(np.mean(gains)),paired_block_mean_ci95=np.quantile(bs,[.025,.975]),blocks=len(ids)))
    dump(out/"hardware/paired-comparisons.json",paired)
    roofline=[]
    frozen=read(out,"hardware/frozen-configs.json",{})
    for row in summaries:
        name=row["map"]
        if not name:
            name=next((p for p in sorted(("1mad","3inst-raw","3inst-normalized","e28b","1mad-opt","3inst-raw-opt","3inst-normalized-opt","e28b-opt"),key=len,reverse=True)
                       if row["variant"].startswith(p+"-")),"")
        cfg=frozen.get(f"{name}-m{row['m']}")
        if not cfg:continue
        n,k,m=row["n"],row["k"],row["m"]
        bm,bn,bk,split,warps,style=cfg
        compressed="D6-target" in row["variant"]
        vendor="vendor-dense" in row["variant"]
        if not (compressed or vendor or "D0-dense-skeleton" in row["variant"]):continue
        weights=(n*k//4+2*((n*k+255)//256)) if compressed else 2*n*k
        workspace=8*n*m*split if split>1 and not vendor else 0
        logical_bytes=weights+2*k*m+2*n*m+workspace
        roofline.append(dict(cache=row["cache"],n=n,k=k,m=m,map=name,variant=row["variant"],
            median_us=row["median_us"],useful_tflops=2*n*k*m/row["median_us"]/1e6,
            minimum_logical_bytes=logical_bytes,minimum_logical_GBs=logical_bytes/row["median_us"]/1000,
            split_k_partial_read_write_bytes=workspace,
            launched_main_workgroups=None if vendor else ((n+bm-1)//bm)*split*(1 if style=="gemv" else (m+bn-1)//bn),
            config=None if vendor else cfg,
            interpretation="lower-bound logical data volume, not measured HBM/L2; excludes read amplification and cache reuse; workgroups do not establish active-CU occupancy"))
    dump(out/"hardware/throughput-model.json",dict(rows=roofline,cache_envelope=read(out,"hardware/cache-envelope.json"),
        physical_traffic="read raw profiler counter definitions and successful dispatch CSVs; never infer from nominal payload"))
    map_headroom=[r for r in paired if r["reference"].startswith("D5") and r["map"].endswith("-opt")
                  and r["relative_latency_gain"]<=-1/9 and r["paired_block_mean_ci95"][1]<=-1/9]
    distinct={(r["n"],r["k"],r["m"]) for r in map_headroom}
    gate=len(distinct)>=2
    practical=[]
    engineering=[]
    for n,k in sorted({(r["n"],r["k"]) for r in cold if r["m"]==1}):
        subset=[r for r in cold if r["n"]==n and r["k"]==k and r["m"]==1]
        vendor={r["block"]:r["event_us"] for r in subset if r["map"]=="e28b-opt" and r["variant"]=="vendor-dense"}
        vendor_transposed={r["block"]:r["event_us"] for r in subset if r["map"]=="e28b-opt" and r["variant"]=="vendor-dense-transposed"}
        dense_skeleton={r["block"]:r["event_us"] for r in subset if r["map"]=="e28b-opt" and r["variant"]=="D0-dense-skeleton"}
        strongest_dense={i:min(vendor[i],vendor_transposed.get(i,np.inf),dense_skeleton[i]) for i in vendor.keys()&dense_skeleton.keys()}
        challenger={r["block"]:r["event_us"] for r in subset if r["map"]=="e28b-opt" and r["variant"]=="D6-target-words"}
        baseline={}
        for r in subset:
            if r["map"] in ("1mad-opt","3inst-normalized-opt") and r["variant"] in ("D6-target","D6-target-words"):
                baseline[r["block"]]=min(baseline.get(r["block"],np.inf),r["event_us"])
        ids=sorted(strongest_dense.keys()&challenger.keys()&baseline.keys())
        if not ids:continue
        def gain_stats(a,b):
            values=np.array([(b[i]-a[i])/b[i] for i in ids])
            means=np.random.default_rng(343498).choice(values,(5000,len(values)),replace=True).mean(1)
            ci=np.quantile(means,[.025,.975])
            return dict(mean=float(values.mean()),paired_block_ci95=ci,passes10=bool(ci[0]>=.10))
        vsvendor=gain_stats(challenger,vendor)
        vsdense=gain_stats(challenger,strongest_dense)
        vscompressed=gain_stats(challenger,baseline)
        practical.append(dict(n=n,k=k,m=1,cache="streaming",candidate="e28b-opt fixed word layout",vs_vendor_dense=vsvendor,vs_dense=vsdense,
            vs_matched_computational=vscompressed,passes=vsdense["passes10"] and vscompressed["passes10"],
            dense_baseline="faster observed matched E28B dense vendor, equivalent transposed vendor, or D0 perblock; conservative measured envelope, not an optimal-vendor claim",
            baseline="best observed1MAD/normalized3INST byte/word in-house variants perblock; conservative baselineoracle; no externalSOTAclaim"))
        engineering.append(dict(n=n,k=k,m=1,best_computational_vs_vendor=gain_stats(baseline,vendor),best_computational_vs_dense=gain_stats(baseline,strongest_dense)))
    practical_pass=sum(r["passes"] for r in practical)>=2
    generator_pass=sum(r["vs_matched_computational"]["passes10"] for r in practical)>=2
    engineering_pass=sum(r["best_computational_vs_dense"]["passes10"] for r in engineering)>=2
    return dict(status="COMPLETE" if warm and cold else "INCONCLUSIVE",timing_summaries=summaries,paired=paired,
                map_cost_gate="ELIGIBLE" if gate else "FAIL",map_cost_configurations=len(distinct),
                map_cost_caveat="cheap F headroom is a feasibility signal, requires ISA/resource corroboration before synthesis; no additive time subtraction",
                practical_gate=dict(status="PASS" if practical_pass else "FAIL",rows=practical),
                generator_specific_gate=dict(status="PASS" if generator_pass else "FAIL",criterion=">=10% vs best matched in-houseQTIPbaseline on>=2native shapes"),
                generic_kernel_engineering=dict(status="PASS" if engineering_pass else "FAIL",rows=engineering,
                    scope="compression/dataflow benefit versus faster measured vendor/D0 dense in a different storage/accuracy class; vendor-only comparison separately retained; not a synthesis-specific or end-to-end claim"),
                conditional_map_search=read(out,"hardware/map-search/decision.json",dict(status="NOT RUN")),
                native_bf16_int4=read(out,"hardware/native-int4/status.json",dict(status="NOT RUN")),
                counters=read(out,"hardware/profiler/status.json",dict(status="NOT MEASURED")),counter_analysis=counter_analysis)


def plots(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dest=out/"analysis"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"figure.dpi":140})
    g=read(out,"rd/global-pilot.json")
    if g:
        rows=g["results"]
        fig,ax=plt.subplots(figsize=(7,3.5),layout="constrained")
        ax.bar([r["context"]["id"] for r in rows],[100*r["relative_gain"] for r in rows],color="#3173a6")
        ax.axhline(10,color="black",ls="--",label="10% continuation criterion")
        ax.axhline(0,color="grey",lw=.7)
        ax.set_ylabel("relative weight NMSE improvement (%)")
        ax.tick_params(axis="x",rotation=15)
        ax.legend()
        fig.savefig(dest/"global-development.png")
        plt.close(fig)
    rates=read(out,"rd/achieved-envelope.json")
    if rates:
        matrices=sorted(set(r["matrix"] for r in rates["results"]))
        fig,axs=plt.subplots(1,len(matrices),figsize=(9,3.8),layout="constrained",squeeze=False)
        for ax,mid in zip(axs[0],matrices):
            rows=[r for r in rates["results"] if r["matrix"]==mid]
            for key,label,marker in (("baseline","measured local envelope","o"),("best_matched","best matched global (G/H)","x")):
                points=[r[key] for r in rows if r.get(key)]
                ax.scatter([r["total_bpw"] for r in points],[r["nmse"] for r in points],label=label,marker=marker,s=45)
            ax.set(title=mid,xlabel="actual total bpw",ylabel="weight NMSE",yscale="log")
            ax.legend()
        fig.savefig(dest/"achieved-rates.png")
        plt.close(fig)
    projection=read(out,"rd/projection.json")
    if projection:
        rows=[r for r in projection["results"] if r["context"]["source"]=="original" and r["context"]["projection"]=="o_proj"
              and r["context"]["model"]=="smollm2"]
        fig,ax=plt.subplots(figsize=(7,3.5),layout="constrained")
        for method,marker in (("rht16-1mad","o"),("dct16-1mad","x")):
            chosen=[r for r in rows if r["challenger"]["method"]==method]
            ax.scatter([r["context"]["layer"] for r in chosen],[100*r["relative_gain"] for r in chosen],label=method,marker=marker,s=50)
        ax.axhline(10,color="black",ls="--")
        ax.set(xlabel="SmolLM2 layer",ylabel="relative weight NMSE improvement (%)")
        ax.legend()
        fig.savefig(dest/"attention-replication.png")
        plt.close(fig)
    timing=read(out,"hardware/timing-summaries.json",[])
    if timing:
        fig,axs=plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
        for ax,(n,k) in zip(axs,((4096,4096),(11008,4096),(4096,11008))):
            best_dense=[]
            for batch in (1,4,16,64):
                available=[r["median_us"] for r in timing if r["cache"]=="streaming-distinct-ring" and r["n"]==n and r["k"]==k and r["m"]==batch
                           and r["map"]=="1mad-opt" and r["variant"] in ("vendor-dense","vendor-dense-transposed","D0-dense-skeleton")]
                if available:best_dense.append((batch,min(available)))
            if best_dense:ax.plot([p[0] for p in best_dense],[p[1] for p in best_dense],marker="s",color="black",ls="--",label="best measured dense")
            for name,variant,label in (("1mad-opt","vendor-dense","dense vendor"),("1mad-opt","D6-target-words","1MAD fast"),("e28b-opt","D6-target-words","E28B fast"),("e28b-opt","D5-cheap-words","cheap map")):
                pts=[r for r in timing if r["cache"]=="streaming-distinct-ring" and r["n"]==n and r["k"]==k and r["map"]==name and r["variant"]==variant]
                pts.sort(key=lambda r:r["m"])
                ax.plot([r["m"] for r in pts],[r["median_us"] for r in pts],marker="o",label=label)
            ax.set(title=f"{n}×{k}",xlabel="tokens",ylabel="projection latency (µs)",xscale="log",yscale="log")
            ax.legend(fontsize=8)
        fig.savefig(dest/"streaming-latency.png")
        plt.close(fig)


def run(out):
    hw=hardware(out)
    g=read(out,"rd/global-pilot.json",dict(status="NOT RUN"))
    gc=read(out,"rd/global-confirmation.json",dict(status="NOT RUN"))
    rates=read(out,"rd/rates.json",dict(status="NOT RUN"))
    achieved_envelope(out,g,rates)
    rc=read(out,"rd/rate-confirmation.json",dict(status="NOT RUN"))
    proj=read(out,"rd/projection.json",dict(status="NOT RUN"))
    projection_evidence=projection_summary(out,proj)
    search=read(out,"search/summary.json",dict(status="NOT RUN"))
    functional=read(out,"functional/summary.json",dict(status="NOT RUN"))
    e28_noninfer=next((r for r in functional.get("map_comparisons",[]) if r["method"]=="local-e28b"),None)
    ni_status="NOT RUN"
    if e28_noninfer:
        ci=e28_noninfer["paired_block_ci95"]
        ni_status="PASS" if ci[1]<=.02 else ("FAIL" if ci[0]>.02 else "INCONCLUSIVE")
    finished=functional["status"]=="PASS" and hw["status"]=="COMPLETE" and (out/"verification/decoder-status.json").exists()
    decision=dict(status="COMPLETE" if finished else "IN PROGRESS",e32_preserved="DOES-NOT-PASS unchanged",e32g=dict(pilot=g["status"],confirmation=gc["status"],summaries=g.get("summaries")),
        e32h=dict(pilot=rates["status"],confirmation=rc["status"],v2=rates.get("v2")),e32i=projection_evidence,
        e34=hw,e31b=search,e35=dict(verification=functional["status"],e28b_nll_noninferiority=ni_status,map_comparisons=functional.get("map_comparisons",[]),
            scope="small frozen Smol single-projection calibration; full Llama NOT RUN; no full native-pipeline or compressed-model execution claim"),
        e33=dict(status="NOT RUN",reason="no separately justified, replicated dependency hypothesis authorized by present results"))
    dump(out/"decision.json",decision)
    records=[json.loads(p.read_text()) for p in (out/"rd/records").glob("*.json")]
    by_stream={r["stream"]:r for r in records}
    pairs=[]
    for point in [*g.get("results",[]),*g.get("controls",[])]:
        for candidate in point.get("candidates",[]):pairs.append((point["baseline"],candidate,.02))
    for point in rates.get("results",[]):
        for candidate in point.get("candidates",[]):pairs.append((point["baseline"],candidate,min(.02,.02*point["cap"])))
    for point in proj.get("results",[]):pairs.append((point["baseline"],point["challenger"],.02))
    pair_rows=[]
    for baseline,candidate,tolerance in pairs:
        row=by_stream[candidate["stream"]]
        row.update(baseline_method=baseline["method"],baseline_bpw=baseline["total_bpw"],
            pair_rate_delta_bpw=candidate["total_bpw"]-baseline["total_bpw"],
            rate_matched=abs(candidate["total_bpw"]-baseline["total_bpw"])<=tolerance,
            relative_gain_vs_local=(baseline["nmse"]-candidate["nmse"])/baseline["nmse"])
        pair_rows.append(dict(stream=row["stream"],baseline_stream=baseline["stream"],**{k:row[k] for k in ("baseline_method","baseline_bpw","pair_rate_delta_bpw","rate_matched","relative_gain_vs_local")}))
    dump(out/"rd/paired-flags.json",pair_rows)
    fields=["id","source","seed","method","rank","precision","total_bytes","total_bpw","nmse","sse","energy","mean_error","relative_rms","baseline_method","baseline_bpw","pair_rate_delta_bpw","rate_matched","relative_gain_vs_local","seconds","stream","payload_sha256","decoded_sha256"]
    with (out/"rd/measurements.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    plots(out)
    print("ANALYSIS",len(records),"deployed streams",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    run(a.out)
