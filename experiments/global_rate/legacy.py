"""Bounded replay of the original E30 template and its four tuning choices."""

from pathlib import Path
import json
import random

import numpy as np
import torch
import triton

from experiments.hardware.computational_frontier import compile_module, timing
from experiments.global_rate.common import manifest
from experiments.global_rate.hardware import cpu_states, event_block, graph_function, numerical_programs, save_kernel
from experiments.synthesis.computational import execute
from experiments.structure.study import dump, sha


def run(out):
    dest=out/"hardware/legacy-replay"
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"summary.json").exists():
        cached=json.loads((dest/"summary.json").read_text())
        if cached["status"]=="PASS" and cached["source_sha256"]==sha(Path("experiments/hardware/computational_frontier.py")):
            print("RESUME legacy replay: original unscaled code unaffected by scaled-weight rounding fix",flush=True)
            return
    n=k=4096
    rng=np.random.default_rng(343489)
    packed=rng.integers(0,256,(n,k//4),dtype=np.uint8)
    states=cpu_states(packed.ravel(),n*k)
    codes=torch.from_numpy(packed).cuda()
    x=torch.from_numpy(rng.normal(0,.3,(k,1)).astype(np.float16)).cuda()
    results=[]
    for name in ("1mad","e28b"):
        program=numerical_programs(out)[name]
        module=compile_module(program,Path("runs/e32g-35/generated"),False,False)
        dense=torch.from_numpy(execute(program,states).astype(np.float16).reshape(n,k)).cuda()
        expected=(dense[:32].double()@x.double()).cpu().numpy()
        output=torch.empty((n,1),device="cuda",dtype=torch.float32)
        vendor=torch.empty((n,1),device="cuda",dtype=torch.float16)
        functions={}
        for bm,bn,bk,warps in ((16,16,64,4),(32,16,64,4),(32,32,64,4),(32,32,128,4)):
            def fn(bm=bm,bn=bn,bk=bk,warps=warps):
                return module.fused_kernel[(triton.cdiv(n,bm),1)](codes,x,output,n,1,k,bm,bn,bk,num_warps=warps,enable_fp_fusion=False)
            kernel=fn()
            np.testing.assert_allclose(output[:32].cpu().numpy(),expected,atol=.025,rtol=.003)
            label=f"legacy-{bm}-{bn}-{bk}-{warps}"
            save_kernel(kernel,dest/(name+"-"+label))
            functions[label]=fn
        functions["vendor-original"]=lambda:torch.mm(dense,x,out=vendor)
        functions["vendor-transposed"]=lambda:torch.mm(x.T,dense.T,out=vendor.T)
        graphs={label:graph_function(fn,16) for label,fn in functions.items()}
        old_harness={label:timing(fn,100) for label,fn in functions.items()}
        for block in range(5):
            labels=list(functions)
            random.Random(343490+block).shuffle(labels)
            for label in labels:
                fn,logical=graphs[label]
                probe=event_block(fn,4)
                repeats=max(4,min(2048,int(120000/max(probe["event_us"],1))))
                measured=event_block(fn,repeats)
                results.append(dict(map=name,variant=label,block=block,n=n,k=k,m=1,
                    event_us=measured["event_us"]/logical,original_triton_harness=old_harness[label],
                    contract="original E30 strict map, no per-tile scale, fused FP32 output vs vendor FP16 output; diagnostic replay only, distinct from primary matched FP16 comparisons"))
        print("LEGACY REPLAY",name,"PASS",flush=True)
    dump(dest/"summary.json",dict(status="PASS",rows=results,
        source_sha256=sha(Path("experiments/hardware/computational_frontier.py")),
        scope="same original four configurations and strict code, current installed stack; original do_bench and graph event protocols both retained; no new tuning sweep"))
