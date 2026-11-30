"""Frozen single-projection Smol calibration, byte-only weights, paired NLL blocks."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from experiments.evaluation.seedlm_model import load_model, token_ids, calibration
from experiments.manifests.weights import PROJECTIONS
from experiments.structure.decoder import frame
from experiments.structure.study import dump, array_sha, sha
from experiments.global_rate.common import OUT, load, manifest, record
from experiments.global_rate.decoder import decode


@torch.inference_mode()
def losses(model, tokens, context=512):
    values=[]
    for window in tokens.split(context):
        logits=model(window[None].cuda(),use_cache=False).logits.float()
        loss=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]),window[1:].cuda(),reduction="sum")
        values.append(dict(nll_sum=float(loss),labels=len(window)-1,nll=float(loss)/(len(window)-1)))
    total=sum(r["nll_sum"] for r in values)
    count=sum(r["labels"] for r in values)
    return dict(nll=total/count,perplexity=float(np.exp(total/count)),labels=count,blocks=values)


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    dest=out/"functional"
    dest.mkdir(parents=True,exist_ok=True)
    plan=dict(status="frozen-before-functional-evaluation",model="SmolLM2-135M",projection="o_proj",layers=[0,5,10,20,25],
        calibration_validation_token_range=[2048,3072],heldout_validation_token_range=[3072,4096],
        test_token_range=[16384,24576],context=512,bos=False,mask="all valid; no padding",model_dtype="FP16",source_dtype="BF16 promotedFP32",fine_tuning=False,
        text_exposure="public WikiText2 previously exposed; new offsets for this locked calibration, no blind data claim",map_noninferiority_nll=.02,
        family="single original projection replacement; other weights dense; reconstructed dense diagnostic forward, no compressed-inference claim",
        choice="all frozen maps at layer0 plus scalar/INT8 anchors; locked best-local vs RHT/DCT at confirmation layers; selection by weight error only",
        native_reference="portable mathematical component parity separately logged; complete sequential native pipeline NOT VALIDATED")
    dump(dest/"frozen-plan.json",plan)
    model=load_model(Path("data/smollm2-135m.safetensors"),Path("data/smollm2"),torch.float16).cuda()
    tokenizer=Tokenizer.from_file("data/smollm2/tokenizer.json")
    validation=token_ids(Path("data/smollm2"),"validation",tokenizer)[2048:4096]
    test=token_ids(Path("data/smollm2"),"test",tokenizer)[16384:24576]
    assert len(validation)==2048 and len(test)==8192
    captured=calibration(model,validation,512,"cuda",layers=plan["layers"])
    dense=losses(model,test)
    probe=test[:128][None].cuda()
    expected=model(probe,use_cache=False).logits.float()
    results=[]
    records=[json.loads(p.read_text()) for p in (out/"rd/records").glob("*.json")]
    for layer in plan["layers"]:
        mid=f"smollm2-l{layer:02d}-o-proj"
        rows=[r for r in records if r["id"]==mid and r.get("source")=="original" and r["total_bpw"]<=2.10]
        locals_=[r for r in rows if r["method"].startswith(("local-","scalar-","vq4-"))]
        if not locals_:
            continue
        baseline=min(locals_,key=lambda r:r["nmse"])
        if layer==0:
            chosen=[r for r in rows if r["method"].startswith("local-") or r["method"] in ("scalar-fitted","rht16-1mad","dct16-1mad")]
        else:
            chosen=[baseline]+[r for r in rows if r["method"] in ("rht16-1mad","dct16-1mad")]
        module=model.model.layers[layer].self_attn.o_proj
        saved=module.weight
        x=load("smollm2",layer,"o_proj").astype(np.float64)
        # Positive practical reference, charged explicit FP16 per-row scales.
        scale=np.maximum(abs(x).max(1)/127,2**-24).astype(np.float16).astype(np.float32)
        q=np.clip(np.rint(x/scale[:,None]),-127,127).astype(np.int8)
        int8=(q.astype(np.float32)*scale[:,None]).astype(np.float16)
        identity=frame(dict(codec="identity",shape=list(x.shape),dtype="<f2"),[saved.detach().cpu().numpy().astype("<f2").tobytes()])
        module.weight=torch.nn.Parameter(torch.from_numpy(decode(identity)).to(device="cuda",dtype=saved.dtype),requires_grad=False)
        actual=model(probe,use_cache=False).logits.float()
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        module.weight=saved
        cases=[(r["method"],decode((out/r["stream"]).read_bytes()),r) for r in chosen]
        hardware_finalist=out/"hardware/map-search/decision.json"
        if layer==0 and hardware_finalist.exists():
            h=json.loads(hardware_finalist.read_text())
            if h.get("winner") and h["winner"].get("real_weight"):
                candidate=h["winner"]["real_weight"]
                cases.append(("hardware-finalist",decode((out/candidate["stream"]).read_bytes()),candidate))
        int8raw=frame(dict(codec="int8-channel",shape=list(x.shape)),[scale.astype("<f2").tobytes(),q.tobytes()])
        int8row=record(out,dict(id=mid,source="original",seed=0),"int8-per-output-channel",int8raw,x)
        cases.append(("int8-per-output-channel",decode(int8raw),int8row))
        try:
            for name,decoded,row in cases:
                error=decoded.astype(np.float64)-x
                output={}
                for label,inputs in (("calibration",captured[layer,"o_proj"][:1024]),("heldout",captured[layer,"o_proj"][1024:2048])):
                    inp=inputs.astype(np.float64)
                    direct=float(np.sum((inp@error.T)**2))
                    energy=float(np.sum((inp@x.T)**2))
                    h=inp.T@inp/len(inp)
                    trace=float(np.sum((error@h)*error)*len(inp))
                    np.testing.assert_allclose(direct,trace,rtol=2e-11,atol=1e-12)
                    output[label]=dict(output_sse=direct,energy=energy,nmse=direct/energy,trace_sse=trace,input_sha256=array_sha(inp))
                module.weight=torch.nn.Parameter(torch.from_numpy(decoded.copy()).to(device="cuda",dtype=saved.dtype),requires_grad=False)
                loss=losses(model,test)
                logits=model(probe,use_cache=False).logits.float()
                logp=torch.log_softmax(expected,dim=-1)
                logq=torch.log_softmax(logits,dim=-1)
                kl=float((logp.exp()*(logp-logq)).sum(-1).mean())
                diff=np.array([a["nll"]-b["nll"] for a,b in zip(loss["blocks"],dense["blocks"])])
                rng=np.random.default_rng(353502)
                means=np.mean(rng.choice(diff,(5000,len(diff)),replace=True),axis=1)
                entry=dict(layer=layer,projection="o_proj",method=name,baseline=baseline["method"],weight_nmse=row["nmse"],
                    total_bpw=row["total_bpw"],stream=row.get("stream"),byte_ledger=row.get("byte_ledger"),output=output,
                    **loss,delta_nll_dense=loss["nll"]-dense["nll"],delta_nll_dense_block_ci95=np.quantile(means,[.025,.975]),
                    logit_kl=kl,logit_max_abs_error=float(abs(logits-expected).max()))
                results.append(entry)
                dump(dest/"measurements-progress.json",dict(dense=dense,results=results))
                print("FUNCTIONAL",layer,name,entry["nll"],entry["output"]["heldout"]["nmse"],flush=True)
        finally:
            module.weight=saved
    # Map-alone noninferiority relative to1MAD with paired token-window intervals.
    maps=[r for r in results if r["layer"]==0 and (r["method"].startswith("local-") or r["method"]=="hardware-finalist")]
    ref=next(r for r in maps if r["method"]=="local-1mad")
    comparisons=[]
    for r in maps:
        diff=np.array([a["nll"]-b["nll"] for a,b in zip(r["blocks"],ref["blocks"])])
        rng=np.random.default_rng(353503)
        means=np.mean(rng.choice(diff,(5000,len(diff)),replace=True),axis=1)
        ci=np.quantile(means,[.025,.975])
        comparisons.append(dict(method=r["method"],reference="local-1mad",delta_nll=float(diff.mean()),paired_block_ci95=ci,
                                noninferior_point=bool(diff.mean()<=.02),noninferior_upper_ci=bool(ci[1]<=.02)))
    dump(dest/"summary.json",dict(status="PASS",plan=plan,dense=dense,results=results,map_comparisons=comparisons,
        data_sha256=dict(calibration_tokens=array_sha(validation.numpy()),test_tokens=array_sha(test.numpy()),tokenizer=sha("data/smollm2/tokenizer.json")),
        identity="exact FP16 dense logit identity; all non-target weights unchanged",full_llama="NOT RUN: no automatic native/full-model escalation from small calibration"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    args=p.parse_args()
    run(args.out)
