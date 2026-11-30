"""Actual archived E32 payloads, extraction/checksum and mapping/chain diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import triton

from experiments.global_rate.common import OUT, OLD, manifest,load,record as save_record
from experiments.global_rate.hardware import (compile_map, cpu_states, event_block, graph_function,
                                               launch, reference, save_kernel,configure_math,numerical_programs)
from experiments.synthesis.computational import Program, references
from experiments.structure.decoder import decode, unframe,frame
from experiments.structure.storage import read_stream
from experiments.structure.study import dump, sha


def run(out):
    configure_math()
    # Bitwise check includes signed zeros, unlike floating array equality.
    all_states=np.arange(65536,dtype=np.uint32)
    state_t=torch.from_numpy(all_states.astype(np.uint16)).cuda()
    scales_t=torch.empty(256,device="cuda",dtype=torch.float16)
    check=torch.empty(65536,device="cuda",dtype=torch.float16)
    fixed_scales=[0.,1.,.014678955078125,.0147705078125,.01555633544921875,.0185089111328125,
                  .0186309814453125,.021453857421875,.0239410400390625,.0263824462890625]
    from experiments.synthesis.computational import execute
    for name,program in numerical_programs(out).items():
        module=compile_map(program,Path("runs/e32g-35/generated"),optimized=name.endswith("-opt"))
        values=execute(program,all_states)
        for scalar in fixed_scales:
            scales_t.fill_(scalar)
            module.materialize[(256,)](state_t,state_t,state_t,scales_t,check,65536,3,False,256,enable_fp_fusion=False)
            oracle=(values*np.float32(np.float16(scalar))).astype(np.float16)
            np.testing.assert_array_equal(check.cpu().numpy().view(np.uint16),oracle.view(np.uint16))
    dump(out/"verification/scaled-state-byte-parity.json",dict(status="PASS",maps=8,states=65536,scales=fixed_scales,
        comparisons=8*65536*len(fixed_scales),comparison="uint16 bit patterns, including signed zeros",rounding="FP32 then FP16"))
    from experiments.global_rate.legacy import run as legacy_replay
    legacy_replay(out)
    dest=out/"hardware"
    configs=json.loads((dest/"frozen-configs.json").read_text())
    frozen=manifest(out)
    panel=json.loads((OLD/"full/llama2-l01-down-proj.json").read_text())["results"]
    rows=[]
    programs=numerical_programs(out)
    source=load("llama2",1,"down_proj")
    cases=[(name,codec) for name,codec in (("1mad","trellis-1mad"),("3inst-raw","trellis-3inst-raw"),("e28b","trellis-e28b"),("3inst-normalized","trellis-3inst-normalized"))]
    cases += [(name+"-opt",codec) for name,codec in list(cases)]
    for name,codec in cases:
        record=next(r for r in panel if r["source"]=="original" and r["codec"]==codec)
        raw=read_stream(OLD/record["stream"])
        meta,chunks,_=unframe(raw)
        assert meta["stride"]==2 and not meta.get("mixed",False)
        scales=np.frombuffer(chunks[0],"<f2").copy()
        packed=np.frombuffer(chunks[1],np.uint8).copy()
        n,k=meta["shape"]
        count=n*k
        states=cpu_states(packed,count)
        program=programs[name]
        module=compile_map(program,Path("runs/e32g-35/generated"),optimized=name.endswith("-opt"))
        expected_weights=decode(raw)
        direct=reference(program.to_dict(),states,scales).reshape(n,k)
        if not name.endswith("-opt"):np.testing.assert_array_equal(direct,expected_weights)
        quality_raw=frame(dict(meta,map=program.to_dict()),chunks)
        quality=save_record(out,dict(id="llama2-l01-down-proj-hardware-lowering",source="original",seed=0),name,quality_raw,source,
            lowering="verified-fast" if name.endswith("-opt") else "strict",encoding="same archived E32 circular bits andFP16scales; no path refit",
            changed_fp16_weights=int(np.sum(direct!=expected_weights)),max_abs_weight_change=float(np.max(abs(direct.astype(np.float32)-expected_weights))))
        np.testing.assert_array_equal(decode(quality_raw),direct)
        p,s,scale,d=(torch.from_numpy(v).cuda() for v in (packed,states,scales,direct))
        materialized=torch.empty_like(d)
        module.materialize[(triton.cdiv(count,256),)](p,s,d,scale,materialized,count,6,False,256,enable_fp_fusion=False)
        np.testing.assert_array_equal(materialized.cpu().numpy().view(np.uint16),direct.view(np.uint16))
        quality["gpu_scaled_weights_byte_parity"]="PASS"
        x=torch.from_numpy(np.random.default_rng(343451).normal(0,.3,(k,1)).astype(np.float16)).cuda()
        partial=torch.empty((32,n,1),device="cuda")
        output=torch.empty((n,1),device="cuda",dtype=torch.float16)
        vout=torch.empty((n,1),device="cuda",dtype=torch.float16)
        configuration=configs[f"{name}-m1"]
        funcs={}
        for path,label in ((0,"D0"),(3,"D3"),(5,"D5"),(6,"D6"),(4,"D4")):
            fn=launch(module,(p,s,d,scale,x,partial,output),(n,k,1),configuration,path,False)
            fn()
            if path in (0,3,6):
                expected=(d.double()@x.double()).cpu().numpy()
                np.testing.assert_allclose(output.cpu().numpy(),expected,atol=.02,rtol=.005)
            funcs[label]=fn
        funcs["vendor-dense"]=lambda:torch.mm(d,x,out=vout)
        checks=torch.empty(triton.cdiv(count,256),device="cuda")
        for path,label in ((1,"D1-extract-checksum"),(6,"D2-map-checksum")):
            def fn(path=path):
                return module.checksum[(triton.cdiv(count,256),)](p,s,d,scale,checks,count,path,False,256,enable_fp_fusion=False)
            kernel=fn()
            save_kernel(kernel,dest/f"{name}-{label}")
            # Every decoded value contributes to a materialized observed checksum.
            oracle=states.astype(np.float32) if path==1 else direct.ravel().astype(np.float32)
            target=oracle.reshape(-1,256).sum(1,dtype=np.float32)
            np.testing.assert_allclose(checks.cpu().numpy(),target,atol=.005,rtol=2e-6)
            funcs[label]=fn
        for label,fn in funcs.items():
            graph,dispatches=graph_function(fn,16)
            for block in range(5):
                measured=event_block(graph,32)
                rows.append(dict(map=name,variant=label,n=n,k=k,m=1,source="real archived E32 llama layer1 down",source_payload_sha256=record["sha256"],
                    event_us=measured["event_us"]/dispatches,host_us=measured["host_us"]/dispatches,block=block,config=configuration,
                    stream_total_bytes=len(quality_raw),original_stream_bytes=len(raw),actual_stream_sha256=quality["payload_sha256"],actual_total_bpw=quality["total_bpw"],actual_weight_nmse=quality["nmse"],
                    resident_bytes=dict(payload=p.numel(),scales=scale.numel()*2,optional_diagnostic_dense=d.numel()*2,optional_diagnostic_prestates=s.numel()*2),
                    gpu_scaled_weights_byte_parity="PASS",note="D6 reads packed+scales only; dense/state buffers are diagnostic comparators, never passed to runtime reconstruction path as weights"))
        # D8 dependent chain: output consumed, varying independent accumulator work.
        short_s=s[:256]
        chainout=torch.empty(256,device="cuda")
        for accumulators in (1,2,4,8):
            for steps in (64,256):
                fn=lambda:module.chain[(1,)](short_s,chainout,steps,256,accumulators,enable_fp_fusion=False)
                kernel=fn()
                save_kernel(kernel,dest/f"{name}-D8-a{accumulators}-s{steps}")
                graph,dispatches=graph_function(fn,4)
                t=event_block(graph,16)
                rows.append(dict(map=name,variant="D8-dependent-map-chain",accumulators=accumulators,steps=steps,event_us=t["event_us"]/dispatches,
                                 note="single-workgroup synthetic dependency stress; not inference, no additive subtraction"))
        dump(dest/"real-payload-diagnostics.json",dict(status="PASS",rows=rows))
        print("REAL PAYLOAD",name,"PASS",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.out)
