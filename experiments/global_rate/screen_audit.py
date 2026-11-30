"""Fixed-planted-factor screening calibration; CPU only, no target-data retuning."""

import numpy as np

from experiments.global_rate.common import OUT
from experiments.global_rate.codecs import encode_factors, RANKS
from experiments.global_rate.decoder import factor_product
from experiments.global_rate.study import select_factors
from experiments.structure.study import dump
import json


def run(out=OUT):
    rng=np.random.default_rng(323804)
    m,n,rank=4096,11008,16
    a=rng.normal(size=(m,rank)).astype(np.float32)
    b=rng.normal(size=(rank,n)).astype(np.float32)/np.sqrt(rank)
    x=(a@b+.2*rng.normal(size=(m,n))).astype(np.float32)
    qa,ra=np.linalg.qr(a.astype(np.float64))
    qb,rb=np.linalg.qr(b.astype(np.float64).T)
    left,s,right=np.linalg.svd(ra@rb.T,full_matrices=False)
    u=np.zeros((m,256),dtype=np.float64)
    vt=np.zeros((256,n),dtype=np.float64)
    singular=np.zeros(256,dtype=np.float64)
    u[:,:rank]=qa@left
    vt[:rank]=right@qb.T
    singular[:rank]=s
    energy=float(np.sum(x.astype(np.float64)**2))
    points=[]
    for r in RANKS[1:]:
        for precision in ("fp16","int8","int4"):
            raw=encode_factors(u,singular,vt,r,precision)
            base=factor_product(raw)
            error=float(np.sum((x.astype(np.float64)-base)**2))/energy
            rate=8*len(raw)/x.size
            points.append(dict(rank=r,precision=precision,total_bpw=rate,residual_energy_fraction=error,
                               energy_heuristic=error*2**(2*rate),factor_bytes=len(raw)))
    fixture=json.loads((out/"verification/planted.json").read_text())["full_shape"]
    selected,rejected=select_factors(points,x,fixture["baseline"])
    useful=[p for p in selected if p["rank"]==16 and p["precision"] in ("fp16","int8")]
    if not useful:raise AssertionError("frozen screen rejected known useful complete-matrix factor tuple")
    dump(out/"verification/screening-power.json",dict(status="PASS",source_seed=323804,shape=[m,n],points=points,selected=selected,
        known_useful_retained=useful,verified_same_source_positive_gain=fixture["gain"],
        scope="fixed planted signal factors, not target-fitted SVD; ranks>16retain zero signal columns and are explicitly costlier controls; no assertion about all unknown useful tuples",
        selection="unchanged frozen select_factors; six rank extremes, two prioritized, one uniformly sampled reject; no tuning on observed real outcomes"))
    print("PASS fixed-planted-factor screening",[(p["rank"],p["precision"]) for p in selected],flush=True)


if __name__=="__main__":run()
