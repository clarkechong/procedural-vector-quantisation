"""Exclusive MI300X attribution with shared extraction/map/MFMA and split-K controls."""

import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass
import importlib.util
import json
from pathlib import Path
import platform
import random
import shutil
import subprocess
import time
import traceback

import numpy as np
import torch
import triton

from experiments.hardware.computational_frontier import lower, assembly_stats
from experiments.structure.decoder import state_map
from experiments.synthesis.computational import Program,Op, references,execute
from experiments.global_rate.common import OUT, manifest
from experiments.structure.study import dump, sha


def configure_math():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False


def optimized_program(program):
    ops=[]
    for op in program.ops:
        if op.code=="FDIV" and not isinstance(op.args[1],str):
            ops.append(Op("FMUL",(op.args[0],float(np.float32(1/np.float32(op.args[1]))))))
        else:ops.append(op)
    return Program(tuple(ops),program.label+"-verified-fast").validate()


def numerical_programs(out):
    m=manifest(out)
    strict={"1mad":references()["qtip-1mad"],"3inst-raw":references()["qtip-3inst"],"e28b":Program.from_dict(m["frozen_maps"]["e28b"])}
    raw=strict["3inst-raw"]
    values=execute(raw,np.arange(65536,dtype=np.uint32))
    rms=float(np.float32(np.sqrt(np.mean(values.astype(np.float64)**2))))
    strict["3inst-normalized"]=Program((*raw.ops,Op("FDIV",(f"r{len(raw.ops)-1}",rms))),"qtip-3inst-rms-normalized").validate()
    return dict(strict,**{name+"-opt":optimized_program(p) for name,p in strict.items()})


KERNELS = r'''
@triton.jit
def map_states(S,O,COUNT:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    s=tl.load(S+i,i<COUNT,0).to(tl.uint32)
    tl.store(O+i,numerical(s),i<COUNT)


@triton.jit
def scaled_fp16(value,scale):
    # AMD can otherwise select v_fma_mixlo_f16 and skip FP32 rounding.
    # The opaque multiply enforces the byte decoder's two-round contract.
    product=tl.inline_asm_elementwise("v_mul_f32 $0, $1, $2;","=v,v,v",[value,scale],dtype=tl.float32,is_pure=True,pack=1)
    return product.to(tl.float16).to(tl.float32)


@triton.jit
def read_state(P, S, D, SCALE, index, valid, PATH: tl.constexpr, ALIGNED: tl.constexpr):
    if PATH == 0:
        return tl.load(D+index, valid, 0).to(tl.float32)
    if PATH == 9:
        byte=tl.load(P+index//2,valid,0).to(tl.uint32)
        code=(byte>>(4*(1-index%2)))&15
        scale=tl.load(SCALE+index//256,valid,0).to(tl.float32)
        return scaled_fp16((code.to(tl.float32)-7.5)*0.2169304578,scale)
    if PATH == 4:
        byte=tl.load(P+index//4,valid,0).to(tl.uint32)
        code=(byte>>(6-2*(index%4)))&3
        scale=tl.load(SCALE+index//256,valid,0).to(tl.float32)
        return scaled_fp16((code.to(tl.float32)-1.5)*0.8944271909999159,scale)
    if PATH == 3:
        state = tl.load(S+index, valid, 0).to(tl.uint32)
    else:
        tile = index//256
        byte = (index%256)//4
        if ALIGNED:
            word = byte//4
            w0 = tl.load(P.to(tl.pointer_type(tl.uint32))+tile*16+word, valid, 0)
            w1 = tl.load(P.to(tl.pointer_type(tl.uint32))+tile*16+(word+1)%16, valid, 0)
            # Convert little-endian loaded words into the big-endian stream orientation.
            v0 = ((w0 & 255)<<24)|((w0 & 65280)<<8)|((w0>>8)&65280)|(w0>>24)
            v1 = ((w1 & 255)<<24)|((w1 & 65280)<<8)|((w1>>8)&65280)|(w1>>24)
            shift = 2*(index%16)
            state = ((v0 << shift) | tl.where(shift == 0, 0, v1 >> (32-shift)))>>16
        else:
            a = tl.load(P+tile*64+byte, valid, 0).to(tl.uint32)
            b = tl.load(P+tile*64+(byte+1)%64, valid, 0).to(tl.uint32)
            c = tl.load(P+tile*64+(byte+2)%64, valid, 0).to(tl.uint32)
            state = (((a<<16)|(b<<8)|c)>>(8-2*(index%4)))&65535
    if PATH == 1:
        return state.to(tl.float32)
    if PATH == 5:
        value = ((state&255)+(state>>8)).to(tl.float32)*0.0095684-2.439942
    else:
        value = numerical(state)
    scale = tl.load(SCALE+index//256, valid, 0).to(tl.float32)
    return scaled_fp16(value,scale)


@triton.jit
def gemm(P,S,D,SCALE,X,O,N:tl.constexpr,K:tl.constexpr,M:tl.constexpr,
         BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr,PATH:tl.constexpr,ALIGNED:tl.constexpr):
    r = tl.program_id(0)*BM+tl.arange(0,BM)
    c = tl.program_id(1)*BN+tl.arange(0,BN)
    kk = tl.arange(0,BK)
    part = tl.program_id(2)
    acc = tl.full((BM,BN),0,tl.float32)
    for step in range(tl.cdiv(K,BK*SPLIT)):
        k = (step*SPLIT+part)*BK+kk
        valid = (r[:,None]<N)&(k[None,:]<K)
        w = read_state(P,S,D,SCALE,r[:,None]*K+k[None,:],valid,PATH,ALIGNED).to(tl.float16)
        x = tl.load(X+k[:,None]*M+c[None,:],(k[:,None]<K)&(c[None,:]<M),0)
        acc += tl.dot(w,x)
    tl.store(O+(part*N+r[:,None])*M+c[None,:],acc,(r[:,None]<N)&(c[None,:]<M))


@triton.jit
def gemv(P,S,D,SCALE,X,O,N:tl.constexpr,K:tl.constexpr,BK:tl.constexpr,SPLIT:tl.constexpr,
         PATH:tl.constexpr,ALIGNED:tl.constexpr,ROWS:tl.constexpr):
    r = tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    k0 = tl.program_id(1)*BK+tl.arange(0,BK)
    acc = tl.full((ROWS,BK),0,tl.float32)
    for step in range(tl.cdiv(K,BK*SPLIT)):
        k = k0+step*BK*SPLIT
        w = read_state(P,S,D,SCALE,r[:,None]*K+k[None,:],(r[:,None]<N)&(k[None,:]<K),PATH,ALIGNED)
        x = tl.load(X+k,k<K,0).to(tl.float32)
        acc += w*x[None,:]
    value = tl.sum(acc,1)
    tl.store(O+tl.program_id(1)*N+r,value,r<N)


@triton.jit
def reduce(P,O,COUNT:tl.constexpr,SPLIT:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    acc=tl.full((BLOCK,),0,tl.float32)
    for j in range(SPLIT):
        acc+=tl.load(P+j*COUNT+i,i<COUNT,0)
    tl.store(O+i,acc,i<COUNT)


@triton.jit
def materialize(P,S,D,SCALE,O,COUNT:tl.constexpr,PATH:tl.constexpr,ALIGNED:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    value=read_state(P,S,D,SCALE,i,i<COUNT,PATH,ALIGNED)
    tl.store(O+i,value,i<COUNT)


@triton.jit
def checksum(P,S,D,SCALE,O,COUNT:tl.constexpr,PATH:tl.constexpr,ALIGNED:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    value=read_state(P,S,D,SCALE,i,i<COUNT,PATH,ALIGNED)
    tl.store(O+tl.program_id(0),tl.sum(value,0))


@triton.jit
def copy_kernel(X,Y,COUNT:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    tl.store(Y+i,tl.load(X+i,i<COUNT,0),i<COUNT)


@triton.jit
def chain(S,O,STEPS:tl.constexpr,BLOCK:tl.constexpr,ACC:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    a=tl.arange(0,ACC)
    s=(tl.load(S+i)[None,:].to(tl.uint32)+a[:,None]*127)&65535
    total=tl.full((ACC,BLOCK),0,tl.float32)
    for j in range(STEPS):
        v=numerical(s)
        total+=v
        s=total.to(tl.uint32,bitcast=True)&65535
    tl.store(O+i,tl.sum(total,0))
'''


def compile_map(program, scratch, optimized=False):
    scratch.mkdir(parents=True, exist_ok=True)
    name = "e34_"+program.key+str(int(optimized))
    path = scratch/(name+".py")
    path.write_text("import triton\nimport triton.language as tl\n\n@triton.jit\ndef numerical(s):\n"+lower(program,dot_bytes=optimized and any(op.code=="BYTESUM" for op in program.ops),fast_div=optimized)+KERNELS)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cpu_states(packed, count):
    i = np.arange(count, dtype=np.int64)
    p = np.asarray(packed, dtype=np.uint8).ravel()
    tile, byte = i//256, (i%256)//4
    a = p[tile*64+byte].astype(np.uint32)
    b = p[tile*64+(byte+1)%64].astype(np.uint32)
    c = p[tile*64+(byte+2)%64].astype(np.uint32)
    return ((((a<<16)|(b<<8)|c)>>(8-2*(i%4)))&65535).astype(np.uint16)


def reference(name, state, scales):
    if name == "cheap":
        s = state.astype(np.uint32)
        values = (((s&255)+(s>>8)).astype(np.float32)*np.float32(.0095684)-np.float32(2.439942))
    elif name == "int2":
        values = ((state.astype(np.uint32)>>14).astype(np.float32)-np.float32(1.5))*np.float32(.8944271909999159)
    elif name == "int4":
        values = ((state.astype(np.uint32)>>12).astype(np.float32)-np.float32(7.5))*np.float32(.2169304578)
    else:
        values = state_map(name)[state]
    return (values*scales[np.arange(len(state))//256].astype(np.float32)).astype(np.float16)


def environment(out):
    dest = out/"hardware"
    dest.mkdir(parents=True, exist_ok=True)
    commands = [["amd-smi", "static", "--json"], ["amd-smi", "metric", "--json"],
                ["amd-smi", "partition", "--json"], ["amd-smi","process","--json"], ["/opt/rocm/bin/rocprofv3", "--version"],
                ["/opt/rocm/bin/rocprofv3-avail", "list", "--help"],
                ["/opt/rocm/bin/rocprofv3-avail", "list", "--agent"],
                ["/opt/rocm/bin/rocprofv3-avail", "list", "--pmc"]]
    logs = []
    for command in commands:
        try:
            p = subprocess.run(command, text=True, capture_output=True, timeout=45)
            logs.append(dict(command=command, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr))
        except (OSError, subprocess.TimeoutExpired) as exc:
            logs.append(dict(command=command, error=str(exc)))
    dump(dest/"environment.json", dict(commands=logs, torch=torch.__version__, triton=triton.__version__,
         hip=torch.version.hip, properties=str(torch.cuda.get_device_properties(0)), platform=platform.platform(),
         torch_build=torch.__config__.show(),
         math_flags=dict(tf32=False,fp16_reduced_precision_reduction=False,bf16_reduced_precision_reduction=False),
         vendor_tuning="PyTorch production BLAS dispatch and its library heuristics; no exhaustive vendor solution-index sweep",
         note="installed profiler may differ from PyTorch HIP runtime; counters require successful actual collection; no clock changes"))


def save_kernel(kernel, dest):
    info = assembly_stats(kernel, dest.with_suffix(".amdgcn"))
    # Triton 3.5 embeds a dataclass GPUTarget inside its metadata tuple.
    # Preserve its actual fields while making the archive JSON compatible.
    def serializable(value):
        if is_dataclass(value):return serializable(asdict(value))
        if isinstance(value,dict):return {k:serializable(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)):return [serializable(v) for v in value]
        return value
    info=serializable(info)
    if "hsaco" in kernel.asm:
        raw = kernel.asm["hsaco"]
        dest.with_suffix(".hsaco").write_bytes(raw if isinstance(raw, bytes) else Path(raw).read_bytes())
    dump(dest.with_suffix(".json"), info)
    return info


def event_block(fn, repeats=64):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    before = time.perf_counter()
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return dict(event_us=1000*start.elapsed_time(end)/repeats, host_us=1e6*(time.perf_counter()-before)/repeats, repeats=repeats)


def graph_function(fn, dispatches=16):
    # Capturing preallocated operations removes host-feed starvation from GPU
    # event timing. First-use/JIT is excluded; graph construction is untimed.
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(dispatches):
            fn()
    return graph.replay,dispatches


def launch(module, tensors, shape, config, path=6, aligned=False,reduce_result=True):
    p, s, d, scale, x, partial, out = tensors
    n, k, m = shape
    bm, bn, bk, split, warps, style = config
    target = partial if split > 1 else out
    def fn():
        if style == "gemv":
            kernel = module.gemv[(triton.cdiv(n,bm),split)](p,s,d,scale,x,target,n,k,bk,split,path,aligned,bm,
                num_warps=warps,enable_fp_fusion=False)
        else:
            kernel = module.gemm[(triton.cdiv(n,bm),triton.cdiv(m,bn),split)](p,s,d,scale,x,target,n,k,m,bm,bn,bk,split,path,aligned,
                num_warps=warps,enable_fp_fusion=False)
        if split > 1 and reduce_result:
            module.reduce[(triton.cdiv(n*m,256),)](partial,out,n*m,split,256)
        return kernel
    return fn


def fixture(out):
    (out/"hardware").mkdir(parents=True,exist_ok=True)
    m = manifest(out)
    programs = numerical_programs(out)
    rows = []
    rng = np.random.default_rng(343401)
    for name, program in programs.items():
        module = compile_map(program, Path("runs/e32g-35/generated"),optimized=name.endswith("-opt"))
        all_states=np.arange(65536,dtype=np.uint16)
        f32_t=torch.empty(65536,device="cuda")
        state_t=torch.from_numpy(all_states).cuda()
        module.map_states[(256,)](state_t,f32_t,65536,256,enable_fp_fusion=False)
        np.testing.assert_array_equal(f32_t.cpu().numpy(),execute(program,np.arange(65536,dtype=np.uint32)))
        expected=execute(program,np.arange(65536,dtype=np.uint32)).astype(np.float16)
        scale_t=torch.ones(256,device="cuda",dtype=torch.float16)
        output_t=torch.empty(65536,device="cuda",dtype=torch.float16)
        kernel=module.materialize[(256,)](state_t,state_t,state_t,scale_t,output_t,65536,3,False,256,enable_fp_fusion=False)
        np.testing.assert_array_equal(output_t.cpu().numpy().view(np.uint16),expected.view(np.uint16))
        save_kernel(kernel,out/"hardware"/(name+"-allstate"))
        # Real FP16 scales at FP32/FP16 tie boundaries expose single-rounding
        # fma_mix lowering that isolated map checks and random scales miss.
        regression_scales=[.014678955078125,.0147705078125,.01555633544921875,.0185089111328125,
                           .0186309814453125,.021453857421875,.0239410400390625,.0263824462890625]
        for scalar in regression_scales:
            scale_t.fill_(scalar)
            module.materialize[(256,)](state_t,state_t,state_t,scale_t,output_t,65536,3,False,256,enable_fp_fusion=False)
            oracle=(execute(program,np.arange(65536,dtype=np.uint32))*np.float32(np.float16(scalar))).astype(np.float16)
            np.testing.assert_array_equal(output_t.cpu().numpy().view(np.uint16),oracle.view(np.uint16))
        for n, k, count_m in ((17, 259, 1), (32, 512, 4), (16, 256, 16)):
            count = n*k
            for pattern in ("random", "zero", "one", "wrap", "cancel"):
                packed = rng.integers(0,256,((count+255)//256)*64,dtype=np.uint8)
                if pattern == "zero": packed[:] = 0
                if pattern == "one": packed[:] = 255
                if pattern == "wrap": packed[:] = np.resize(np.array([128,0,0,1],np.uint8),len(packed))
                if pattern == "cancel":packed[:]=0
                states = cpu_states(packed,count)
                scales = rng.choice(np.array([0.,2**-14,.01,1.,1024.],np.float16),(count+255)//256)
                if pattern=="cancel":scales[:]=1024
                dense = reference(program.to_dict(), states,scales).reshape(n,k)
                x = rng.normal(0,.1,(k,count_m)).astype(np.float16)
                if pattern=="cancel":
                    x[:]=np.where(np.arange(k)%2,-.0625,.0625)[:,None]
                    x[-1]+=.0009765625
                tensors = (torch.from_numpy(packed).cuda(),torch.from_numpy(states).cuda(),torch.from_numpy(dense).cuda(),
                    torch.from_numpy(scales).cuda(),torch.from_numpy(x).cuda(),torch.empty((8,n,count_m),device="cuda"),torch.empty((n,count_m),device="cuda"))
                expected = dense.astype(np.float64)@x.astype(np.float64)
                p4=rng.integers(0,256,(count+1)//2,dtype=np.uint8)
                if pattern=="zero":p4[:]=0
                if pattern=="one":p4[:]=255
                if pattern=="wrap":p4[:]=np.resize(np.array([128,0,0,1],np.uint8),len(p4))
                if pattern=="cancel":p4[:]=0
                for aligned in (False,True):
                    for path in (0,3,4,5,6,9):
                        used=tensors
                        weight=dense
                        if path in (4,5):
                            weight=reference("int2" if path==4 else "cheap",states,scales).reshape(n,k)
                        if path==9:
                            used=(torch.from_numpy(p4).cuda(),*tensors[1:])
                            code=np.stack((p4>>4,p4&15),axis=1).ravel()[:count].astype(np.float32)
                            value=(code-np.float32(7.5))*np.float32(.2169304578)
                            weight=(value*scales[np.arange(count)//256].astype(np.float32)).astype(np.float16).reshape(n,k)
                        expected=weight.astype(np.float64)@x.astype(np.float64)
                        config=(16,16,64,8,4,"gemm")
                        fn = launch(module,used,(n,k,count_m),config,path,aligned)
                        fn()
                        actual=tensors[-1].cpu().numpy()
                        # Absolute error scaled by sum(|w*x|) bounds cancellation cases.
                        bound=2e-5*(abs(weight.astype(np.float64))@abs(x.astype(np.float64)))+.002
                        if pattern=="cancel":bound=np.minimum(bound,.02)
                        assert np.all(abs(actual-expected)<=bound), (name,n,k,pattern,path,aligned,float(abs(actual-expected).max()))
                        # Also exercise the actual deployed FP16 output pointer.
                        # The first check isolates accumulation from output
                        # rounding; this check charges a half ULP at the oracle.
                        deployed=torch.empty_like(tensors[-1],dtype=torch.float16)
                        launch(module,(*used[:-1],deployed),(n,k,count_m),config,path,aligned)()
                        got=deployed.cpu().numpy().astype(np.float64)
                        assert np.isfinite(got).all(),"nonfinite deployed fixture output"
                        rounded=expected.astype(np.float16)
                        assert np.isfinite(rounded).all(),"fixture output exceeds finite FP16 contract"
                        rounding=.5*abs(np.spacing(rounded).astype(np.float64))
                        assert np.all(abs(got-expected)<=bound+rounding),(name,n,k,pattern,path,aligned,"FP16 output",float(abs(got-expected).max()))
                        rows.append(dict(name=name,n=n,k=k,m=count_m,pattern=pattern,path=path,aligned=aligned,max_abs_error=float(abs(actual-expected).max()),
                            max_abs_fp16_output_error=float(abs(got-expected).max()),finite=bool(np.isfinite(actual).all() and np.isfinite(got).all())))
    dump(out/"verification/hardware-fixtures.json",dict(status="PASS",cases=rows,scaled_state_regression=dict(maps=8,states=65536,scales=regression_scales,comparisons=8*65536*len(regression_scales),byte_exact=True),tolerance="2e-5 sum abs products +.002 per output; FP16 operands FP32 reduction; deployed FP16 output additionally allows half oracle ULP", maxscale="finite fixtures up to1024; FP16 max scaling with unrestricted maps can overflow and is not a legal finite workload"))


def configs(m):
    if m == 1:
        return [(r,1,bk,split,4,"gemv") for r in (1,2,4) for bk in (256,512) for split in (4,16)] + [(bm,16,bk,split,4,"gemm") for bm in (16,32) for bk in (64,128) for split in (1,8,32)]
    return [(bm,bn,bk,split,4,"gemm") for bm in (16,32) for bn in (16,32) for bk in (64,128) for split in (1,8,32)]


def run(out, quick=False):
    configure_math()
    environment(out)
    fixture(out)
    dest=out/"hardware"
    m=manifest(out)
    programs=numerical_programs(out)
    lowering_comparisons=[]
    states_all=np.arange(65536,dtype=np.uint32)
    for name in ("1mad","3inst-raw","e28b","3inst-normalized"):
        strict=execute(programs[name],states_all)
        fast=execute(programs[name+"-opt"],states_all)
        lowering_comparisons.append(dict(map=name,strict_program=programs[name].to_dict(),fast_effective_program=programs[name+"-opt"].to_dict(),
            exact_fp32_states=int(np.sum(strict==fast)),exact_fp16_states=int(np.sum(strict.astype(np.float16)==fast.astype(np.float16))),
            max_abs_fp32_difference=float(np.max(abs(strict-fast))),
            fast_ir_json_bytes=len(json.dumps(programs[name+"-opt"].to_dict(),sort_keys=True,separators=(",",":")).encode()),
            interpretation="separately serialized effective map, not silently substituted strict semantics; real archived bits quality checked separately"))
    dump(dest/"lowering-comparisons.json",lowering_comparisons)
    modules={name:compile_map(p,Path("runs/e32g-35/generated"),optimized=name.endswith("-opt")) for name,p in programs.items()}
    rng=np.random.default_rng(343402)
    tuning=[]
    frozen={}
    results=[]
    for n,k in ((4096,4096),(11008,4096),(4096,11008)):
        count=n*k
        packed=rng.integers(0,256,((count+255)//256)*64,dtype=np.uint8)
        states=cpu_states(packed,count)
        scales=rng.uniform(.005,.025,(count+255)//256).astype(np.float16)
        p=torch.from_numpy(packed).cuda()
        p4=torch.from_numpy(rng.integers(0,256,(count+1)//2,dtype=np.uint8)).cuda()
        s=torch.from_numpy(states).cuda()
        scale=torch.from_numpy(scales).cuda()
        for batch in (1,4,16,64):
            x=torch.from_numpy(rng.normal(0,.3,(k,batch)).astype(np.float16)).cuda()
            partial=torch.empty((32,n,batch),device="cuda")
            output=torch.empty((n,batch),device="cuda",dtype=torch.float16)
            vendor_out=torch.empty((n,batch),device="cuda",dtype=torch.float16)
            funcs={}
            dense_by_name={}
            for name,module in modules.items():
                ref=reference(programs[name].to_dict(),states,scales).reshape(n,k)
                d=torch.from_numpy(ref).cuda()
                dense_by_name[name]=d
                tensors=(p,s,d,scale,x,partial,output)
                # Equal24 tuning configurations on development shape; transfer to native shapes.
                key=f"{name}-m{batch}"
                if n==4096 and k==4096:
                    trials=[]
                    for config in configs(batch):
                        try:
                            fn=launch(module,tensors,(n,k,batch),config,6,False)
                            first_start=time.perf_counter()
                            kernel=fn()
                            torch.cuda.synchronize()
                            first_seconds=time.perf_counter()-first_start
                            tuning_dir=dest/"tuning-assembly"
                            tuning_dir.mkdir(exist_ok=True)
                            trial_tag="-".join(map(str,config))
                            resources=save_kernel(kernel,tuning_dir/f"{name}-m{batch}-{trial_tag}")
                            actual=output[:16].cpu().numpy()
                            expected=(d[:16].float()@x.float()).cpu().numpy()
                            np.testing.assert_allclose(actual,expected,atol=.02,rtol=.005)
                            graph,logical=graph_function(fn,8)
                            t=event_block(graph,8)
                            t["event_us"]/=logical
                            t["host_us"]/=logical
                            trial=dict(name=name,batch=batch,config=config,first_use_wall_seconds=first_seconds,
                                       first_use_note="first observed phase dispatch; compiler cache may be primed by CPU-only preparation",resources=resources,**t)
                        except Exception:
                            trial=dict(name=name,batch=batch,config=config,error=traceback.format_exc())
                        trials.append(trial)
                    tuning.extend(trials)
                    good=[t for t in trials if "error" not in t]
                    if not good: raise AssertionError("all hardware configurations failed")
                    frozen[key]=min(good,key=lambda t:t["event_us"])["config"]
                    dump(dest/"tuning.json",tuning)
                    dump(dest/"frozen-configs.json",frozen)
                config=frozen[key]
                for path,label in ((0,"D0-dense-skeleton"),(3,"D3-prestates"),(5,"D5-cheap"),(6,"D6-target"),(4,"D4-int2")):
                    for aligned in (False,True) if path in (5,6) else (False,):
                        tag=f"{name}-{label}-{'words' if aligned else 'bytes'}"
                        fn=launch(module,tensors,(n,k,batch),config,path,aligned)
                        compiled=fn()
                        save_kernel(compiled,dest/f"{n}x{k}-m{batch}-{tag}")
                        funcs[tag]=fn
                funcs[name+"-vendor-dense"]=lambda d=d:torch.mm(d,x,out=vendor_out)
                funcs[name+"-vendor-dense-transposed"]=lambda d=d:torch.mm(x.T,d.T,out=vendor_out.T)
                temp=torch.empty((n,k),device="cuda",dtype=torch.float16)
                def standalone(module=module,temp=temp):
                    module.materialize[(triton.cdiv(count,256),)](p,s,d,scale,temp,count,6,False,256,enable_fp_fusion=False)
                    torch.mm(temp,x,out=vendor_out)
                funcs[name+"-D7-materialize-vendor"]=standalone
                if config[3]>1:
                    funcs[name+"-main-kernel-only"]=launch(module,tensors,(n,k,batch),config,6,True,reduce_result=False)
                    split=int(config[3])
                    def reduce_only(module=module,split=split):
                        return module.reduce[(triton.cdiv(n*batch,256),)](partial,output,n*batch,split,256)
                    rk=reduce_only()
                    save_kernel(rk,dest/f"{n}x{k}-m{batch}-{name}-reduction")
                    funcs[name+"-reduce-only"]=reduce_only
            # Ordinary INT4 carries4bits perweight, a storage/quality anchor,
            # not a matched2bit synthesis competitor.
            module=modules["1mad"]
            cfg=frozen[f"1mad-m{batch}"]
            funcs["inhouse-int4"]=launch(module,(p4,s,dense_by_name["1mad"],scale,x,partial,output),(n,k,batch),cfg,9,False)
            funcs["inhouse-int4"]()
            # Warm block randomization, every variant validated/warmed before timers.
            for fn in funcs.values():
                for _ in range(3): fn()
            graphs={name:graph_function(fn) for name,fn in funcs.items()}
            for block in range(5):
                names=list(funcs)
                random.Random(343410+block).shuffle(names)
                for name in names:
                    graph_fn,dispatches=graphs[name]
                    probe=event_block(graph_fn,4)
                    repetitions=max(8,min(2048,int(120000/max(probe["event_us"],1))))
                    t=event_block(graph_fn,repetitions if not quick else 8)
                    t["event_us"]/=dispatches
                    t["host_us"]/=dispatches
                    t["logical_operations"]=t["repeats"]*dispatches
                    host=event_block(funcs[name],16)
                    mapname=next((pname for pname in sorted(programs,key=len,reverse=True) if name.startswith(pname+"-")),"1mad")
                    cfg=frozen.get(f"{mapname}-m{batch}",frozen[f"1mad-m{batch}"])
                    bm,bn,bk,split,warps,style=cfg
                    padded_k=triton.cdiv(k,bk*split)*bk*split
                    issued=2*triton.cdiv(n,bm)*bm*padded_k*(1 if style=="gemv" else triton.cdiv(batch,bn)*bn)
                    results.append(dict(n=n,k=k,m=batch,cache="warm-repeated",block=block,variant=name,host_dispatch_us=host["host_us"],
                        useful_flops=(split-1)*n*batch if "reduce-only" in name else 2*n*k*batch,
                        nominal_issued_operand_flops=issued if "vendor" not in name and "reduce-only" not in name else None,
                        issued_scope="template padded arithmetic estimate, excludes generator/reduction; vendor issued work unmeasured",
                        split_k_partial_bytes=4*n*batch*split if split>1 and "vendor" not in name else 0,
                        harness_provisioned_partial_bytes=partial.numel()*partial.element_size(),
                        harness_torch_allocated_bytes=torch.cuda.memory_allocated(),
                        packed_runtime_required_bytes=dict(payload=p.numel(),scales=scale.numel()*scale.element_size(),
                            activation=x.numel()*x.element_size(),output=output.numel()*output.element_size(),
                            partial=4*n*batch*split if split>1 else 0),
                        memory_note="harness allocation includes optional dense/prestate/materialize comparators andgraphs;D6reads packed/scales only; logical workspace and provisionedmax split buffer distinguished",
                        launches=1 if "-only" in name else ((2 if "D7" in name else 1) if "vendor" in name else (2 if split>1 else 1)),
                        component_note="component-only diagnostics have partial-output contracts; do not subtract as additive cycle attribution" if "-only" in name else None,
                        output_dtype="FP16",accumulation_dtype="FP32",timing="16operation graph; event and host graph amortized; direct host dispatch separate",**t))
                dump(dest/"timings.json",results)
            print("HARDWARE",n,k,batch,"warm complete",flush=True)
    dump(dest/"summary.json",dict(status="COMPLETE",timings=len(results),shapes=3,blocks=5,regime="warm repeated; streaming separately measured",tuning_budget="24strict+24verifiedfast permap/shapeclass; both transferred unchanged to rectangular shapes",
        external_compressed_baseline="primaryFP16 uses in-house INT2/INT4; installedPyTorchHIP INT4 is a separateBF16 reference in native-int4/status.json; noSOTAclaim",
        bf16="separate nativeHIP INT4 and matched denseBF16 experiment; computational kernels remainFP16"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--fixture",action="store_true")
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(2)
    (fixture if args.fixture else run)(args.out,**({} if args.fixture else dict(quick=args.quick)))


if __name__=="__main__":main()
