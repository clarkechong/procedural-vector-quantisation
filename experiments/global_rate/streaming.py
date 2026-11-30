"""Measured cache envelope and >1GiB distinct-payload streaming benchmark."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import triton

from experiments.global_rate.common import OUT, manifest
from experiments.global_rate.hardware import compile_map, event_block, graph_function, launch, save_kernel,configure_math,numerical_programs,cpu_states
from experiments.synthesis.computational import Program, references
from experiments.structure.study import dump


def envelope(out):
    module=compile_map(references()["qtip-1mad"],Path("runs/e32g-35/generated"))
    rows=[]
    for mib in (1,4,16,64,128,256,512,1024):
        count=mib*1024*1024//4
        x=torch.rand(count,device="cuda")
        y=torch.empty_like(x)
        fn=lambda:module.copy_kernel[(triton.cdiv(count,1024),)](x,y,count,1024)
        g,dispatches=graph_function(fn,4)
        for block in range(5):
            t=event_block(g,8)
            us=t["event_us"]/dispatches
            rows.append(dict(mib=mib,block=block,event_us=us,nominal_read_write_GBs=2*mib*1024*1024/us/1000))
        del x,y
    dump(out/"hardware/cache-envelope.json",dict(status="MEASURED",rows=rows,
         notes="combined read/write copy payload throughput, engineering attainable envelope; cannot label all traffic HBM without counters; advertised4MiBL2 plus256MiBL3"))


def run(out):
    configure_math()
    dest=out/"hardware"
    frozen=json.loads((dest/"frozen-configs.json").read_text())
    m=manifest(out)
    programs=numerical_programs(out)
    modules={n:compile_map(p,Path("runs/e32g-35/generated"),optimized=n.endswith("-opt")) for n,p in programs.items()}
    envelope(out)
    results=[]
    for n,k in ((4096,4096),(11008,4096),(4096,11008)):
        count=n*k
        payload_bytes=((count+255)//256)*64
        ring=math.ceil(1024**3/payload_bytes)
        # Independent runtime-random packed codes, not a single repeated payload.
        gen=torch.Generator(device="cuda").manual_seed(343420+n+k)
        payload=torch.randint(0,256,(ring,payload_bytes),dtype=torch.uint8,device="cuda",generator=gen)
        payload4=torch.randint(0,256,(ring,(count+1)//2),dtype=torch.uint8,device="cuda",generator=gen)
        scales=torch.rand((ring,(count+255)//256),device="cuda",generator=gen,dtype=torch.float32).mul_(.02).add_(.005).half()
        dense=torch.empty((ring,n,k),device="cuda",dtype=torch.float16)
        dummy=torch.empty(1,device="cuda",dtype=torch.uint16)
        prestates=torch.empty((ring,count),device="cuda",dtype=torch.uint16)
        extraction_module=modules["1mad"]
        for i in range(ring):
            extraction_module.materialize[(triton.cdiv(count,256),)](payload[i],dummy,dummy,scales[i],prestates[i],count,1,False,256,enable_fp_fusion=False)
        np.testing.assert_array_equal(prestates[0,:256].cpu().numpy(),cpu_states(payload[0,:64].cpu().numpy(),256))
        for name,module in modules.items():
            for i in range(ring):
                module.materialize[(triton.cdiv(count,256),)](payload[i],dummy,dummy,scales[i],dense[i],count,6,False,256,enable_fp_fusion=False)
            # All256-ish dense matrices materialized outside timing; their8GiB
            # working set and packed1GiB both exceed advertised last-level cache.
            for batch in (1,4,16,64):
                x=torch.randn((k,batch),device="cuda",dtype=torch.float16,generator=gen)*.3
                partial=torch.empty((32,n,batch),device="cuda")
                output=torch.empty((n,batch),device="cuda",dtype=torch.float16)
                vout=torch.empty((n,batch),device="cuda",dtype=torch.float16)
                config=frozen[f"{name}-m{batch}"]
                order=np.random.default_rng(343421).permutation(ring)
                functions={}
                for path,label,aligned in ((0,"D0-dense-skeleton",False),(3,"D3-prestates",False),(5,"D5-cheap",False),(5,"D5-cheap-words",True),(6,"D6-target",False),(6,"D6-target-words",True),(4,"D4-int2",False),(9,"D4-int4",False)):
                    codes=payload4 if path==9 else payload
                    fns=[launch(module,(codes[i],prestates[i],dense[i],scales[i],x,partial,output),(n,k,batch),config,path,aligned) for i in order]
                    for fn in fns:fn()
                    def sweep(fns=fns):
                        for fn in fns:fn()
                    graph,dispatches=graph_function(sweep,1)
                    functions[label]=(graph,ring)
                fns=[lambda i=int(i):torch.mm(dense[i],x,out=vout) for i in order]
                def vendor(fns=fns):
                    for fn in fns:fn()
                functions["vendor-dense"]=graph_function(vendor,1)[0],ring
                # Equivalent operands/output view allow the vendor library to
                # choose its alternative orientation without online copies in
                # our code. Any internal library work remains inside capture.
                torch.mm(dense[0],x,out=vout)
                expected_vendor=vout.clone()
                torch.mm(x.T,dense[0].T,out=vout.T)
                torch.testing.assert_close(vout,expected_vendor,atol=.02,rtol=.005)
                def vendor_transposed():
                    for i in order:
                        torch.mm(x.T,dense[int(i)].T,out=vout.T)
                functions["vendor-dense-transposed"]=graph_function(vendor_transposed,1)[0],ring
                names=list(functions)
                for block in range(5):
                    random.Random(343430+block).shuffle(names)
                    for label in names:
                        fn,logical=functions[label]
                        measure=event_block(fn,4)
                        results.append(dict(n=n,k=k,m=batch,map=name,variant=label,cache="streaming-distinct-ring",block=block,
                            event_us=measure["event_us"]/logical,host_us=measure["host_us"]/logical,
                            ring_matrices=ring,ring_packed_bytes=payload4.numel() if label=="D4-int4" else payload.numel(),ring_dense_bytes=dense.numel()*2,
                            ring_diagnostic_prestates_bytes=prestates.numel()*2,
                            payload_bytes_per_matrix=(count+1)//2 if label=="D4-int4" else payload_bytes,device_scale_bytes_per_matrix=scales.shape[1]*2,
                            config=config,physical_HBM_bytes="NOT MEASURED unless successful profiler counters"))
                    dump(dest/"streaming-timings.json",results)
                print("STREAMING",n,k,batch,name,flush=True)
                del functions
        del payload,payload4,scales,dense,prestates
    dump(dest/"streaming-summary.json",dict(status="COMPLETE",rows=len(results),counter_caveat="working set1GiB packed and8GiB dense > advertised256MiBL3; independent cache envelope retained; physicalHBM traffic requires counters"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.out)
