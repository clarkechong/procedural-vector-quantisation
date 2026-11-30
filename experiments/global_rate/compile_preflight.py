"""CPU-only Triton compilation; no device kernels launched or timed."""

from pathlib import Path
import time
import traceback

import torch
from triton.runtime.jit import MockTensor

from experiments.global_rate.common import OUT,manifest
from experiments.global_rate.hardware import compile_map,configs,numerical_programs
from experiments.synthesis.computational import Program,references
from experiments.structure.study import dump


def run(out=OUT):
    m=manifest(out)
    programs=numerical_programs(out)
    p,s,d,c,x=[MockTensor(t) for t in (torch.uint8,torch.uint16,torch.float16,torch.float16,torch.float16)]
    rows=[]
    for name,program in programs.items():
        module=compile_map(program,Path("runs/e32g-35/generated"),optimized=name.endswith("-opt"))
        for batch in (1,4,16,64):
            for cfg in configs(batch):
                bm,bn,bk,split,warps,style=cfg
                output=MockTensor(torch.float32 if split>1 else torch.float16)
                start=time.perf_counter()
                try:
                    if style=="gemv":
                        module.gemv.warmup(p,s,d,c,x,output,4096,4096,bk,split,6,False,bm,grid=(1,1),num_warps=warps,enable_fp_fusion=False)
                    else:
                        module.gemm.warmup(p,s,d,c,x,output,4096,4096,batch,bm,bn,bk,split,6,False,grid=(1,1,1),num_warps=warps,enable_fp_fusion=False)
                    row=dict(map=name,batch=batch,config=cfg,status="COMPILED",seconds=time.perf_counter()-start)
                except Exception:
                    row=dict(map=name,batch=batch,config=cfg,status="FAILED",error=traceback.format_exc(),seconds=time.perf_counter()-start)
                rows.append(row)
            dump(out/"hardware/cpu-compilation-preflight.json",dict(status="COMPLETE" if len(rows)==768 else "IN PROGRESS",rows=rows,
                execution="CPU compiler only; MockTensor signatures, no device launches; first timing-phase dispatch may use primed compiler cache"))
            print("CPU COMPILE",name,batch,"complete",flush=True)


if __name__=="__main__":run()
