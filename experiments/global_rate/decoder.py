"""Byte-only decoder for charged global factors and independently reset mixed tiles."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys

import numpy as np

from experiments.structure.decoder import (decode as local_decode, frame, indices,
                                           state_map, unframe,ledger as local_ledger)


def byte_ledger(payload):
    meta,chunks,header=unframe(payload)
    method=meta["codec"]
    if method=="global-hybrid":
        parts={"header":header}
        for name,raw in zip(("factor","residual"),chunks):
            for field,size in byte_ledger(raw)["bytes_by_field"].items():
                parts[f"{name}.{field}"]=size
    elif method=="global-factors":
        names=("factor_a","factor_b") if meta["precision"]=="fp16" else ("factor_a_scales","factor_a_codes","factor_b_scales","factor_b_codes")
        parts=dict(header=header,**dict(zip(names,map(len,chunks))))
    elif method=="mixed-tiles":
        parts=dict(header=header,**dict(zip(("scales","modes","payload"),map(len,chunks))))
    elif method=="mixed-vq-tiles":
        parts=dict(header=header,**dict(zip(("low_dictionary","high_dictionary","modes","payload"),map(len,chunks))))
    elif method=="int8-channel":
        parts=dict(header=header,scales=len(chunks[0]),payload=len(chunks[1]))
    else:
        parts=local_ledger(payload)["bytes_by_category"]
    if sum(parts.values())!=len(payload):raise AssertionError("recursive byte ledger")
    return dict(total_bytes=len(payload),bytes_by_field=parts,header_policy="includes canonical metadata/IR/literals; no separately uncharged model-specific parameters")


def factors(payload):
    meta, chunks, _ = unframe(payload)
    if meta["codec"] != "global-factors":
        raise ValueError("factor codec")
    m, n = meta["shape"]
    r, precision = meta["rank"], meta["precision"]
    if not isinstance(r, int) or not 0 <= r <= min(m, n):
        raise ValueError("rank")
    shapes = ((m, r), (r, n))
    if precision == "fp16":
        if len(chunks) != 2 or [len(c) for c in chunks] != [m*r*2, r*n*2]:
            raise ValueError("FP16 factor size")
        return tuple(np.frombuffer(c, "<f2").astype(np.float32).reshape(s)
                     for c, s in zip(chunks, shapes))
    if precision not in ("int8", "int4") or len(chunks) != 4:
        raise ValueError("factor precision/sections")
    bits = int(precision[3:])
    out = []
    for i, shape in enumerate(shapes):
        scale = np.frombuffer(chunks[2*i], "<f4")
        if len(scale) != r or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("factor scale")
        q = indices(chunks[2*i+1], int(np.prod(shape)), bits).reshape(shape)-(1 << (bits-1))
        out.append(q.astype(np.float32)*(scale[None, :] if i == 0 else scale[:, None]))
    return tuple(out)


def factor_product(payload):
    a, b = factors(payload)
    # FP64 deterministic mathematical product, then a declared FP32 intermediate.
    return (a.astype(np.float64)@b.astype(np.float64)).astype(np.float32)


def decode(payload):
    meta, chunks, _ = unframe(payload)
    method = meta["codec"]
    if method == "int8-channel":
        m, n = meta["shape"]
        if len(chunks) != 2 or len(chunks[0]) != 2*m or len(chunks[1]) != m*n:
            raise ValueError("INT8 sizes")
        scale = np.frombuffer(chunks[0], "<f2").astype(np.float32)
        q = np.frombuffer(chunks[1], np.int8).astype(np.float32).reshape(m,n)
        value = (q*scale[:,None]).astype(np.float16)
        if not np.isfinite(value).all():
            raise ValueError("nonfinite INT8")
        return value
    if method=="mixed-vq-tiles":
        shape=tuple(meta["shape"])
        if len(shape)!=2 or any(type(v) is not int or v<=0 for v in shape):
            raise ValueError("mixed VQ shape")
        count=int(np.prod(shape))
        tiles=(count+255)//256
        low,high=meta["low_bits"],meta["high_bits"]
        if meta["d"]!=4 or not 0<=low<high<=5 or len(chunks)!=4:
            raise ValueError("mixed VQ descriptor")
        modes=np.frombuffer(chunks[2],np.uint8)
        if len(modes)!=tiles or np.any((modes!=low)&(modes!=high)):
            raise ValueError("mixed VQ modes")
        result=np.empty((tiles,256),np.float32)
        offset=0
        for bits,table_raw in zip((low,high),chunks[:2]):
            if len(table_raw)!=(1<<bits)*4*2:raise ValueError("VQ table bytes")
            table=np.frombuffer(table_raw,"<f2").astype(np.float32).reshape(1<<bits,4)
            selected=np.flatnonzero(modes==bits)
            length=len(selected)*8*bits
            ids=indices(chunks[3][offset:offset+length],len(selected)*64,bits)
            result[selected]=table[ids].reshape(len(selected),256)
            offset+=length
        if offset!=len(chunks[3]) or not np.isfinite(result).all():raise ValueError("mixed VQ payload")
        return result.ravel()[:count].reshape(shape).astype(np.float16)
    if method not in ("global-factors", "global-hybrid", "mixed-tiles"):
        result=local_decode(payload)
        if not np.isfinite(result).all():raise ValueError("nonfinite local reconstruction")
        return result
    shape = tuple(meta["shape"])
    if len(shape) != 2 or any(type(s) is not int or s <= 0 for s in shape):
        raise ValueError("shape")
    if method == "global-factors":
        result = factor_product(payload)
    elif method == "global-hybrid":
        if len(chunks) != 2:
            raise ValueError("hybrid sections")
        base = factor_product(chunks[0])
        residual = decode(chunks[1])
        if base.shape != shape or residual.shape != shape:
            raise ValueError("hybrid shape")
        result = residual if unframe(chunks[0])[0]["rank"] == 0 else base+residual.astype(np.float32)
    else:
        count = int(np.prod(shape))
        tiles = (count+255)//256
        if len(chunks) != 3:
            raise ValueError("mixed sections")
        scales = np.frombuffer(chunks[0], "<f2").astype(np.float32)
        modes = np.frombuffer(chunks[1], np.uint8)
        if len(scales) != tiles or len(modes) != tiles or np.any(modes > 4):
            raise ValueError("mixed scale/mode count")
        result = np.zeros((tiles, 256), dtype=np.float32)
        mapping = state_map(meta["map"]) if meta["kind"] == "trellis" else None
        offset = 0
        for bits in range(1, 5):
            selected = np.flatnonzero(modes == bits)
            size = len(selected)*32*bits
            raw = chunks[2][offset:offset+size]
            if len(raw) != size:
                raise ValueError("truncated mixed payload")
            if len(selected):
                if meta["kind"] == "trellis":
                    data = np.frombuffer(raw, np.uint8).reshape(-1, 32*bits)
                    bit = np.arange(256)*bits
                    byte, shift = bit//8, 8-bit % 8
                    for start in range(0, len(data), 4096):
                        block = data[start:start+4096]
                        s = ((block[:, byte].astype(np.uint32) << 16)
                             | (block[:, (byte+1) % (32*bits)].astype(np.uint32) << 8)
                             | block[:, (byte+2) % (32*bits)].astype(np.uint32))
                        s = (s >> shift.astype(np.uint32)) & 65535
                        ids = selected[start:start+len(block)]
                        result[ids] = mapping[s]*scales[ids, None]
                elif meta["kind"] == "scalar":
                    levels = np.asarray(meta["levels"][str(bits)], dtype=np.float16).astype(np.float32)
                    if len(levels) != 1 << bits or not np.isfinite(levels).all():
                        raise ValueError("scalar dictionary")
                    ids = indices(raw, len(selected)*256, bits).reshape(-1, 256)
                    result[selected] = levels[ids]*scales[selected, None]
                else:
                    raise ValueError("mixed kind")
            offset += size
        if offset != len(chunks[2]):
            raise ValueError("trailing mixed payload")
        result = result.ravel()[:count].reshape(shape)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite reconstruction")
    result = result.astype(np.float16)
    if not np.isfinite(result).all():
        raise ValueError("FP16 overflow")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs", type=Path)
    args = p.parse_args()
    jobs = json.loads(args.jobs.read_text())
    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            name = str(args[0])
            if any(s in name for s in ("safetensors", "/data/", "/inputs/", "/controls/", "/rd/", "/functional/")):
                raise PermissionError(name)
    sys.addaudithook(audit)
    for i, job in enumerate(jobs):
        raw = Path(job["stream"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == job["payload_sha256"]
        value = decode(raw)
        assert hashlib.sha256(value.tobytes()).hexdigest() == job["decoded_sha256"], job["stream"]
        if i % 50 == 0:
            print(f"verified {i+1}/{len(jobs)}", flush=True)
    assert not any(m in sys.modules for m in ("experiments.global_rate.codecs", "experiments.manifests.weights", "experiments.structure.codecs"))
    print(f"PASS {len(jobs)} streams; source access denied; encoder not imported", flush=True)
    print(json.dumps(dict(peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)


if __name__ == "__main__":
    main()
