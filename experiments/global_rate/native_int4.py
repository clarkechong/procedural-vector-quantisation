"""Installed PyTorch HIP INT4 anchor, separately matched BF16 precision."""

import argparse
import math
from pathlib import Path
import random
import time
import traceback

import numpy as np
import torch

from experiments.global_rate.common import OUT
from experiments.global_rate.hardware import configure_math,event_block,graph_function
from experiments.structure.study import dump


def pack(codes,inner=8):
    values=(codes[:,::2]<<4)|codes[:,1::2]
    return torch.ops.aten._convert_weight_to_int4pack(values.contiguous(),inner)


def scale_zero(n,k,group=64):
    q=torch.empty((k//group,n,2),device="cuda",dtype=torch.bfloat16)
    q[:,:,0]=.015625
    q[:,:,1]=0
    return q


def run(out):
    configure_math()
    dest=out/"hardware/native-int4"
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    try:
        # Independent nonconstant layout fixture, then exact rounded BF16
        # operands. This also confirms actual installedHIP support, not merely
        # aCUDA dispatch registration or theoretical documentation support.
        gen=torch.Generator(device="cuda").manual_seed(343480)
        n,k=128,256
        codes=torch.randint(0,16,(n,k),device="cuda",dtype=torch.uint8,generator=gen)
        native=pack(codes)
        qsz=scale_zero(n,k)
        x=torch.randn((4,k),device="cuda",dtype=torch.bfloat16,generator=gen)*.25
        actual=torch.ops.aten._weight_int4pack_mm(x,native,64,qsz)
        weights=((codes.float()-8)*.015625).to(torch.bfloat16)
        expected=(x.double()@weights.double().T).cpu().numpy()
        got=actual.float().cpu().numpy()
        np.testing.assert_allclose(got,expected,atol=.01,rtol=.01)
        dump(dest/"fixture.json",dict(status="PASS",n=n,k=k,m=4,max_abs_error=float(abs(got-expected).max()),
             formula="bf16((unsigned4bitcode-8)*bf16scale+bf16zero)",group=64,scale=.015625,zero=0,
             source="https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/cuda/int4mm.cu",torch_git=torch.version.git_version))
        for n,k in ((4096,4096),(11008,4096),(4096,11008)):
            count=n*k
            ring=math.ceil(1024**3/(count//2))
            packed=[]
            dense=[]
            start=time.perf_counter()
            for i in range(ring):
                code=torch.randint(0,16,(n,k),device="cuda",dtype=torch.uint8,generator=gen)
                packed.append(pack(code))
                dense.append(((code.float()-8)*.015625).to(torch.bfloat16))
            torch.cuda.synchronize()
            packing_seconds=time.perf_counter()-start
            qsz=scale_zero(n,k)
            for batch in (1,4,16,64):
                x=torch.randn((batch,k),device="cuda",dtype=torch.bfloat16,generator=gen)*.25
                y=torch.empty((batch,n),device="cuda",dtype=torch.bfloat16)
                for cache,indices in (("warm-repeated",[0]),("streaming-distinct-ring",list(range(ring)))):
                    def native_fn():
                        for i in indices:
                            torch.ops.aten._weight_int4pack_mm(x,packed[i],64,qsz)
                    def dense_fn():
                        for i in indices:
                            torch.mm(x,dense[i].T,out=y)
                    functions={"pytorch-hip-native-int4":native_fn,"vendor-dense-bf16":dense_fn}
                    graphs={name:graph_function(fn,4) for name,fn in functions.items()}
                    for block in range(5):
                        names=list(functions)
                        random.Random(343481+block).shuffle(names)
                        for name in names:
                            fn,logical=graphs[name]
                            probe=event_block(fn,2)
                            repeats=max(4,min(2048,int(120000/max(probe["event_us"],1))))
                            t=event_block(fn,repeats)
                            rows.append(dict(n=n,k=k,m=batch,variant=name,cache=cache,block=block,event_us=t["event_us"]/logical/len(indices),
                                host_graph_amortized_us=t["host_us"]/logical/len(indices),logical_operations=t["repeats"]*logical*len(indices),
                                activation_dtype="BF16",output_dtype="BF16",group_size=64,inner_k_tiles=8,
                                resident_code_bytes=packed[0].numel()*packed[0].element_size(),resident_scale_zero_bytes=qsz.numel()*qsz.element_size(),
                                ring_codes_bytes=sum(p.numel()*p.element_size() for p in packed),ring_dense_bytes=2*n*k*ring,
                                packing_and_dense_reference_seconds=packing_seconds,
                                storage_class="4bit codes plus twoBF16scale/zero fields per64weights; not matched-rate/quality with2bit methods",
                                allocation="native API allocates output at graph capture; replay reuses graph-pool addresses; not host allocation latency"))
                        dump(dest/"timings.json",rows)
                    print("NATIVE INT4",n,k,batch,cache,flush=True)
            del packed,dense
        dump(dest/"status.json",dict(status="PASS",rows=len(rows),source="installed PyTorch HIP native INT4, not an in-house decoder",precision="separateBF16 experiment; do not ratio directly against FP16kernel points",model_quality="NOT MEASURED: native operator/random legal codes; no full-model INT4 claim"))
    except Exception:
        (dest/"failure.log").write_text(traceback.format_exc())
        dump(dest/"status.json",dict(status="FAIL",reason="installed nativeHIP INT4 contract failed; no failed measurements accepted",completed_rows=len(rows)))
        print(traceback.format_exc(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.out)
