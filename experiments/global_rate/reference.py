"""Portable mathematical checks against pinned QTIP functions, without CUDA installs."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.linalg import hadamard
import torch

from experiments.global_rate.common import OUT, load
from experiments.global_rate.hadamard import get_had36
from experiments.reference.qtip.tailbite import pack_path
from experiments.structure.fast_trellis import quantize
from experiments.structure.decoder import circular_states, state_map
from experiments.structure.study import dump, sha


PIN = Path("/tmp/qtip-official")


def extract(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


def run(out=OUT):
    torch.set_num_threads(2)
    ns = dict(torch=torch, math=math, utils=SimpleNamespace(clean=lambda:None))
    had_path = PIN/"lib/utils/matmul_had.py"
    extract(had_path, {"get_had36", "get_hadK", "is_pow2", "matmul_hadU", "matmul_hadUt"}, ns)
    # Only576=36*16 used; other generic orders are deliberately not called.
    ns["get_had36"] = lambda:torch.tensor(get_had36(), dtype=torch.float64)
    math_path=PIN/"lib/utils/math_utils.py"
    extract(math_path, {"block_LDL", "regularize_H"}, ns)
    size=576
    eye=torch.eye(size,dtype=torch.float64)
    U=ns["matmul_hadU"](eye)
    UT=ns["matmul_hadUt"](eye)
    # Independently constructed Kronecker order from butterfly coordinate algebra.
    explicit=np.kron(get_had36(),hadamard(16)).astype(np.float64)/24
    # matmul_hadU's reshape order can transpose the small Hadamard orientation.
    np.testing.assert_allclose(U.numpy(),explicit.T,rtol=0,atol=1e-15)
    np.testing.assert_allclose((U@UT).numpy(),np.eye(size),rtol=0,atol=2e-14)
    rng=np.random.default_rng(353501)
    W=load("smollm2",0,"q_proj").astype(np.float64)
    X=rng.normal(size=(1024,size))
    H=X.T@X/len(X)
    SU=rng.choice([-1.,1.],size)
    SV=rng.choice([-1.,1.],size)
    wt=torch.from_numpy(W)
    su,sv=torch.from_numpy(SU),torch.from_numpy(SV)
    transformed=ns["matmul_hadUt"](ns["matmul_hadUt"](wt.T*sv).T*su)
    explicit_w=U.numpy()@np.diag(SV)@W@np.diag(SU)@UT.numpy()
    np.testing.assert_allclose(transformed.numpy(),explicit_w,rtol=2e-12,atol=1e-12)
    inverse=(U.T@transformed@U).numpy()*SV[:,None]*SU[None]
    np.testing.assert_allclose(inverse,W,rtol=0,atol=3e-14)
    reg=ns["regularize_H"](torch.from_numpy(H.copy()),.01)
    expected=H+.01*np.trace(H)/size*np.eye(size)
    np.testing.assert_allclose(reg.numpy(),expected,rtol=1e-14,atol=1e-14)
    HR=ns["matmul_hadUt"](ns["matmul_hadUt"](reg*su).T*su)
    L,D=ns["block_LDL"](HR,16)
    blockdiag=torch.block_diag(*list(D))
    np.testing.assert_allclose((L@blockdiag@L.T).numpy(),HR.numpy(),rtol=1e-11,atol=1e-11)
    # Independent block Gaussian elimination, compare every Schur update.
    residual=HR.numpy().copy()
    lind=np.eye(size)
    for start in range(0,size,16):
        stop=start+16
        if stop<size:
            lower=np.linalg.solve(residual[start:stop,start:stop],residual[stop:,start:stop].T).T
            lind[stop:,start:stop]=lower
            residual[stop:,stop:]-=lower@residual[start:stop,stop:]
    np.testing.assert_allclose(lind,L.numpy(),rtol=1e-10,atol=1e-11)
    # Verify exact upstream packing methods on small closed paths independently.
    cbpath=PIN/"lib/codebook/bitshift.py"
    cb=next(n for n in ast.parse(cbpath.read_text()).body if isinstance(n,ast.ClassDef) and n.name=="bitshift_codebook")
    funcs=[n for n in cb.body if isinstance(n,ast.FunctionDef) and n.name in ("pack_trellis","unpack_trellis")]
    for f in funcs: f.decorator_list=[]
    packns=dict(torch=torch,math=math)
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(cbpath),"exec"),packns)
    dummy=SimpleNamespace(L=16,K=2,V=1)
    raw=rng.integers(0,256,64,dtype=np.uint8).tobytes()
    path=circular_states(raw,256,2)
    words=packns["pack_trellis"](dummy,torch.from_numpy(path[None].astype(np.int32)))
    unpack=packns["unpack_trellis"](dummy,words,256)
    np.testing.assert_array_equal(unpack.numpy()[0],path)
    assert words.numpy().astype(">u2").tobytes()==raw==pack_path(path)
    # Full-size-small-projection feedback with deterministic rounded scalar
    # quantizer: isolates upstream layout/feedback algebra from trellis optimizer.
    perm=torch.arange(256).reshape(2,8,2,4,2).permute(1,3,2,0,4).flatten()
    inv=torch.argsort(perm)
    qns=dict(torch=torch,tqdm=lambda x:x,utils=SimpleNamespace(clean=lambda:None),_PERMUTE=perm,_INV_PERMUTE=inv)
    ldlpath=PIN/"lib/algo/ldlq.py"
    extract(ldlpath,{"LDLQ"},qns)
    class Quantizer:
        idx_dtype=torch.int32
        @staticmethod
        def quantize(value):
            q=torch.round(value*32)/32
            return q,torch.zeros_like(q,dtype=torch.int32)
    args=SimpleNamespace(td_x=16,td_y=16,V=1)
    lower=L.clone()
    lower[torch.arange(size),torch.arange(size)]=0
    ref,_=qns["LDLQ"](transformed,lower,Quantizer(),args,buf_cols=64,for_kernel=True)
    independent=np.zeros_like(W)
    trace=[]
    for stop in range(size,0,-16):
        start=stop-16
        target=transformed.numpy()[:,start:stop]+(transformed.numpy()[:,stop:]-independent[:,stop:])@lower.numpy()[stop:,start:stop]
        independent[:,start:stop]=np.round(target*32)/32
        trace.append(float(np.max(abs(independent[:,start:stop]-ref.numpy()[:,start:stop]))))
    np.testing.assert_allclose(independent,ref.numpy(),rtol=0,atol=1e-14)
    dump(out/"verification/native-components.json",dict(status="PASS",projection="full SmolLM2 layer0 q576x576",dtype="FP64 mathematical component audit",
        upstream_pin="e90c6688c8dfae326a3a81b5eb032db7c6680ec0",upstream_source_sha256={str(p.relative_to(PIN)):sha(p) for p in (had_path,math_path,cbpath,ldlpath)},
        checks=["SU/SV global RHT explicit Kronecker and inverse","regularization","block LDL reconstruction and independent Schur updates","circular upstream pack/unpack exact bytes","full576x576 native16x16 swizzle and feedback every block vs independent recurrence"],
        feedback_block_max_errors=trace,calibration="synthetic1024inputs for mathematical audit only; not model calibration", CUDA_parity="NOT RUN: AMD device; no upstream CUDA kernels installed",
        full_native_pipeline="NOT VALIDATED: feedback audit uses scalar quantizer to isolate algebra; sequential native lookup-free full-model encoding not claimed",
        interpretation="component-level parity permits small matched-map calibration; does not establish published no-FT native-QTIP quality reproduction"))
    print("PASS portable native component reference",flush=True)


if __name__=="__main__":run()
