"""Actual installed-profiler replay; raw unsupported/permission failures preserved."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.global_rate.common import OUT, manifest
from experiments.global_rate.hardware import compile_map, cpu_states, launch, reference, save_kernel,configure_math,numerical_programs
from experiments.synthesis.computational import Program, references
from experiments.structure.study import dump


def profile_process(command,timeout):
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
    try:
        stdout,stderr=process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # Kill this collection's workload as well as its wrapper before the
        # next exclusive GPU phase. Preserve partial diagnostics on timeout.
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        stdout,stderr=process.communicate()
        raise subprocess.TimeoutExpired(command,timeout,output=stdout,stderr=stderr)
    return subprocess.CompletedProcess(command,process.returncode,stdout,stderr)


def workload(out, path, name, batch=1, streaming=False):
    configure_math()
    m=manifest(out)
    program=numerical_programs(out)[name]
    module=compile_map(program,Path("runs/e32g-35/generated"),optimized=name.endswith("-opt"))
    n=k=4096
    count=n*k
    rng=np.random.default_rng(343450)
    packed=rng.integers(0,256,count//4,dtype=np.uint8)
    states=cpu_states(packed,count)
    scales=rng.uniform(.005,.025,count//256).astype(np.float16)
    dense=reference(program.to_dict(),states,scales).reshape(n,k)
    tensors=(torch.from_numpy(packed).cuda(),torch.from_numpy(states).cuda(),torch.from_numpy(dense).cuda(),torch.from_numpy(scales).cuda(),
             torch.from_numpy(rng.normal(0,.3,(k,batch)).astype(np.float16)).cuda(),torch.empty((32,n,batch),device="cuda"),torch.empty((n,batch),device="cuda",dtype=torch.float16))
    frozen=json.loads((out/"hardware/frozen-configs.json").read_text())
    config=frozen[f"{name}-m{batch}"]
    if streaming:
        ring=256
        payload=torch.randint(0,256,(ring,count//4),device="cuda",dtype=torch.uint8,generator=torch.Generator(device="cuda").manual_seed(343451))
        scales_t=torch.full((count//256,),.01,device="cuda",dtype=torch.float16)
        dummy=torch.empty(1,device="cuda",dtype=torch.uint16)
        dense_ring=torch.empty((ring,n,k),device="cuda",dtype=torch.float16) if path==0 else torch.empty(1,device="cuda",dtype=torch.float16)
        if path==0:
            for i in range(ring):
                module.materialize[((count+255)//256,)](payload[i],dummy,dummy,scales_t,dense_ring[i],count,6,False,256,enable_fp_fusion=False)
        torch.cuda.synchronize()
        for i in range(ring):
            local=(payload[i],dummy,dense_ring[i] if path==0 else dense_ring,scales_t,tensors[4],tensors[5],tensors[6])
            launch(module,local,(n,k,batch),config,path,False)()
        torch.cuda.synchronize()
        print("PROFILE STREAMING COMPLETE",name,path,ring,"distinct matrices",flush=True)
        return
    fn=launch(module,tensors,(n,k,batch),config,path,False)
    kernel=fn()
    for _ in range(10):fn()
    torch.cuda.synchronize()
    print("PROFILE WORKLOAD COMPLETE",name,path,batch,flush=True)


def collect(out):
    from experiments.global_rate.profile_collect import collect as collect_counters
    return collect_counters(out,profile_process)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--workload",action="store_true")
    p.add_argument("--streaming",action="store_true")
    p.add_argument("--path",type=int,default=6)
    p.add_argument("--map",default="1mad")
    a=p.parse_args()
    torch.set_num_threads(2)
    workload(a.out,a.path,a.map,streaming=a.streaming) if a.workload else collect(a.out)
