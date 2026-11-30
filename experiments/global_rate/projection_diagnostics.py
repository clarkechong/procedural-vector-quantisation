"""Descriptive weight covariance and stored-scale choices; separate from activationH."""

import numpy as np

from experiments.structure.decoder import transform,unframe


def scales(out,x,rows,multipliers):
    targets={}
    result=[]
    choices=np.asarray(multipliers)
    for row in rows:
        if row["metadata"]["codec"]!="trellis":continue
        geometry=row["metadata"].get("geometry","native")
        if geometry not in targets:
            y=transform(x,geometry).reshape(-1,256)
            targets[geometry]=np.maximum(np.sqrt(np.mean(y.astype(np.float64)**2,axis=1)),2**-24).astype(np.float32)
        _,chunks,_=unframe((out/row["stream"]).read_bytes())
        actual=np.frombuffer(chunks[0],"<f2").astype(np.float64)
        ratio=actual/targets[geometry]
        ids=np.argmin(abs(ratio[:,None]-choices[None]),axis=1)
        counts=np.bincount(ids,minlength=len(choices))
        result.append(dict(method=row["method"],geometry=geometry,tiles=len(actual),
            counts=dict(zip(map(str,multipliers),map(int,counts))),
            fraction_outside_historical_range=float(np.mean((choices[ids]<.9)|(choices[ids]>1.1))),
            endpoint_fraction=float(np.mean((ids==0)|(ids==len(choices)-1)))))
    return result


def covariance(x):
    values=np.asarray(x,dtype=np.float32).reshape(-1,16)
    stride=max(1,len(values)//65536)
    sample=values[::stride][:65536].astype(np.float64)
    cov=np.cov(sample,rowvar=False)
    eig=np.linalg.eigvalsh(cov)
    diagonal=np.diag(np.diag(cov))
    return dict(dimension=16,vectors=len(sample),sampling="deterministic native-flat strided weights; no activation inputs",
                covariance=cov,eigenvalues=eig,off_diagonal_frobenius_fraction=float(np.linalg.norm(cov-diagonal)/max(np.linalg.norm(cov),1e-300)))
