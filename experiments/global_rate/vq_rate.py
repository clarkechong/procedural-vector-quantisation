"""Charged4D VQ with real adjacent index widths at low supporting rates."""

import math

import numpy as np

from experiments.structure import codecs as old
from experiments.structure.decoder import frame,pack_indices
from experiments.global_rate.codecs import error_rows


def allocate_pair(low,high,low_error,high_error,budget,assemble):
    modes=np.full(len(low_error),low,np.uint8)
    initial=assemble(modes)
    if len(initial)>budget:return None
    gain=np.asarray(low_error)-np.asarray(high_error)
    order=np.argsort(-gain,kind="stable")
    upgrades=min(len(modes),(budget-len(initial))//8,int(np.sum(gain>0)))
    modes[order[:upgrades]]=high
    raw=assemble(modes)
    while len(raw)>budget and upgrades:
        upgrades-=1
        modes[order[upgrades]]=low
        raw=assemble(modes)
    return raw,modes,upgrades


def encode(x,budget,offset=None,seed=323400):
    """Fit bounded local tables, then exact equal-cost tile mode assignment.

    Fixed widths are included to avoid unnecessary mode metadata. Tables and
    assignments are fitted to source weights only, identically for local/global.
    """
    x=old.checked(x)
    count=x.size
    tiles=(count+255)//256
    data=old.groups(x,256)
    values=data.reshape(-1,4)
    base=None if offset is None else old.groups(offset,256)
    maximum=min(5,max(1,math.ceil(4*8*budget/count)))
    items={}
    options=[]
    zero=frame(dict(codec="zero",shape=list(x.shape)),[])
    if len(zero)<=budget:
        options.append((float(error_rows(data,np.zeros_like(data),base).sum()),zero,dict(mode="zero",table_bytes=0)))
    for bits in range(maximum+1):
        k=1<<bits
        table,training=old.fit_vq(x,d=4,k=k,seed=seed)
        ids=old.nearest(values,table).reshape(tiles,64)
        decoded=table[ids].reshape(tiles,256).astype(np.float16)
        error=error_rows(data,decoded,base)
        items[bits]=dict(table=table,ids=ids,error=error,training=training)
        raw=frame(dict(codec="vq",shape=list(x.shape),d=4,k=k),
                  [table.astype("<f2").tobytes(),pack_indices(ids.ravel()[:(count+3)//4],bits)])
        if len(raw)<=budget:
            options.append((float(error.sum()),raw,dict(mode="fixed-vq",bits_per_vector=bits,table_bytes=table.size*2)))
    for low in range(maximum):
        high=low+1
        meta=dict(codec="mixed-vq-tiles",shape=list(x.shape),d=4,low_bits=low,high_bits=high)
        def assemble(modes):
            raw=b"".join(pack_indices(items[b]["ids"][modes==b],b) for b in (low,high))
            return frame(meta,[items[low]["table"].astype("<f2").tobytes(),
                               items[high]["table"].astype("<f2").tobytes(),modes.astype(np.uint8).tobytes(),raw])
        assignment=allocate_pair(low,high,items[low]["error"],items[high]["error"],budget,assemble)
        if assignment is None:continue
        raw,modes,upgrades=assignment
        objective=float(np.where(modes==low,items[low]["error"],items[high]["error"]).sum())
        options.append((objective,raw,dict(mode="mixed-vq",low_bits=low,high_bits=high,
                        mode_counts={str(low):int(tiles-upgrades),str(high):int(upgrades)},
                        assignment="exact within fixed adjacent encoded-width pair; minimum over testedpairs andfixedformats",
                        table_bytes=(items[low]["table"].size+items[high]["table"].size)*2)))
    if not options:
        raw=frame(dict(codec="zero",shape=list(x.shape)),[])
        if len(raw)>budget:raise ValueError("budget smaller than zero header")
        return raw,dict(mode="zero")
    _,raw,info=min(options,key=lambda t:(t[0],len(t[1])))
    info["training"]={str(b):v["training"] for b,v in items.items()}
    return raw,info
