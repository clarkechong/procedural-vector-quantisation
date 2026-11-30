"""Bounded scale search, real mixed-rate allocation and quantized global factors."""

import math
from pathlib import Path
import time

import numpy as np
import torch

from experiments.structure import codecs as old
from experiments.structure.decoder import frame, pack_indices, unframe
from experiments.global_rate.decoder import decode, factors, factor_product


# Seventeen logarithmically spaced values plus all historical points, shared by methods.
SCALES = tuple(sorted(set(np.geomspace(.5, 4., 17).tolist()+[.9, 1., 1.1])))
RANKS = (0, 4, 8, 16, 32, 64, 128, 256)


def error_rows(x, decoded, offset=None, reference=None):
    y = np.asarray(decoded, dtype=np.float32)
    if offset is not None:
        y = (y+offset).astype(np.float16).astype(np.float32)
        x = x+offset if reference is None else reference
    return np.sum((y.astype(np.float64)-x.astype(np.float64))**2, axis=1)


def scalar_stream(x, bits, multipliers=SCALES, learned=False, symmetric=False):
    data = old.groups(old.checked(x), 256)
    base = np.maximum(np.sqrt(np.mean(data.astype(np.float64)**2, axis=1)), 2**-24)
    levels = old.gaussian_levels(bits)
    if symmetric and bits > 1:
        q = (1 << (bits-1))-1
        levels = np.r_[np.arange(-q, q+1), q].astype(np.float32)
        levels /= np.sqrt(np.mean(levels**2))
    # Fitted codebooks use deterministic normalized-source Lloyd refinement;
    # every scale and level is rounded before the winning assignments are scored.
    if learned:
        z = (data/base[:, None]).ravel()
        # Fixed bounded deterministic sample, independent of confirmation labels.
        z = z[::max(1, len(z)//262144)]
        for _ in range(12):
            ids = np.argmin(abs(z[:, None]-levels[None]), axis=1)
            counts = np.bincount(ids, minlength=len(levels))
            sums = np.bincount(ids, weights=z, minlength=len(levels))
            levels = np.where(counts, sums/np.maximum(counts, 1), levels).astype(np.float32)
    levels = levels.astype(np.float16).astype(np.float32)
    best = np.full(len(data), np.inf)
    scales = np.empty(len(data), dtype=np.float16)
    assignment = np.empty(data.shape, dtype=np.uint8)
    chosen = np.empty(len(data), dtype=np.float32)
    # Nearest *rounded deployed* levels, not rounding normalized thresholds.
    for multiplier in multipliers:
        s = np.maximum((base*multiplier).astype(np.float16), np.float16(2**-24))
        for start in range(0, len(data), 2048):
            block = data[start:start+2048]
            deployed = (s[start:start+len(block), None].astype(np.float32)*levels[None]).astype(np.float16).astype(np.float32)
            ids = np.argmin(abs(block[:, :, None]-deployed[:, None, :]), axis=2)
            values = np.take_along_axis(deployed, ids, axis=1)
            err = error_rows(block, values)
            take = err < best[start:start+len(block)]
            dest = start+np.flatnonzero(take)
            best[dest], scales[dest], assignment[dest], chosen[dest] = err[take], s[dest], ids[take], multiplier
    payload = frame(dict(codec="scalar", shape=list(x.shape), bits=bits, group=256,
                         learned=learned, symmetric=symmetric, geometry="native"),
                    [levels.astype("<f2").tobytes(), scales.astype("<f2").tobytes(), pack_indices(assignment, bits)])
    return payload, dict(scale_endpoint_fraction=float(np.mean((chosen == min(multipliers)) | (chosen == max(multipliers)))),
                         fraction_outside_old_range=float(np.mean((chosen < .9) | (chosen > 1.1))))


def unpack_tiles(payload):
    meta, chunks, _ = unframe(payload)
    if meta["codec"] == "trellis":
        bits = meta["stride"]
        scales, stream = np.frombuffer(chunks[0], "<f2"), chunks[1]
    elif meta["codec"] == "scalar":
        bits = meta["bits"]
        scales, stream = np.frombuffer(chunks[1], "<f2"), chunks[2]
    else:
        raise ValueError("tile codec")
    return meta, scales, np.frombuffer(stream, np.uint8).reshape(-1, 32*bits)


class Bank:
    def __init__(self, x, kind, spec="1mad", multipliers=SCALES, offset=None, cache=None, reference=None, max_bits=4):
        self.x = old.checked(x)
        self.kind, self.spec, self.multipliers = kind, spec, multipliers
        self.data = old.groups(self.x, 256)
        self.offset = None if offset is None else old.groups(offset, 256)
        self.reference = None if reference is None else old.groups(reference, 256)
        self.items, self.seconds = {}, {}
        self.cache = None if cache is None else Path(cache)
        self.max_bits = max_bits

    def ensure(self, bits):
        if bits in self.items:
            return
        start = time.perf_counter()
        if bits == 0:
            entry = dict(error=error_rows(self.data, np.zeros_like(self.data), self.offset, self.reference),
                         scales=np.zeros(len(self.data), dtype=np.float16), raw=np.empty((len(self.data), 0), np.uint8))
        else:
            cached = None if self.cache is None else self.cache/f"bits{bits}.bin"
            if cached is not None and cached.exists():
                payload, audit = cached.read_bytes(), dict(reused_verified_encoder_cache=True)
            elif self.kind == "trellis":
                payload = old.trellis(self.x, self.spec, stride=bits, multipliers=self.multipliers)
                audit = {}
            else:
                payload, audit = scalar_stream(self.x, bits, self.multipliers, learned=True)
            if cached is not None and not cached.exists():
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(payload)
            meta, scales, raw = unpack_tiles(payload)
            decoded = old.groups(decode(payload), 256)
            entry = dict(payload=payload, meta=meta, scales=scales, raw=raw,
                         error=error_rows(self.data, decoded, self.offset, self.reference), audit=audit)
        self.items[bits] = entry
        self.seconds[bits] = time.perf_counter()-start

    def mixed(self, budget):
        """Exact best assignment for each adjacent pair of already encoded modes.

        Equal 32-byte incremental costs permit sorting tile gains. The minimum
        across these adjacent-pair models is bounded, not unrestricted knapsack.
        """
        tiles = len(self.data)
        options = []
        zero = frame(dict(codec="zero",shape=list(self.x.shape)),[])
        if len(zero)<=budget:
            self.ensure(0)
            options.append((float(self.items[0]["error"].sum()),zero,dict(modes={"0":tiles},assignment="all-zero mode; header only",bytes=len(zero))))
        max_bits = min(self.max_bits, int(math.ceil(8*budget/self.x.size)))
        for low in range(max_bits):
            high = low+1
            if (3+32*low)*tiles+128 > budget:
                continue
            self.ensure(low)
            self.ensure(high)
            meta = dict(codec="mixed-tiles", shape=list(self.x.shape), kind=self.kind,
                        map=self.spec if self.kind == "trellis" else None)
            if self.kind == "scalar":
                meta["levels"] = {str(b): np.frombuffer(unframe(self.items[b]["payload"])[1][0], "<f2").tolist()
                                  for b in (low, high) if b}
            def assemble(modes):
                scale = np.zeros(tiles, dtype=np.float16)
                raw = []
                for b in (low, high):
                    selected = np.flatnonzero(modes == b)
                    scale[selected] = self.items[b]["scales"][selected]
                    raw.append(self.items[b]["raw"][selected].tobytes())
                return frame(meta, [scale.astype("<f2").tobytes(), modes.astype(np.uint8).tobytes(), b"".join(raw)])
            modes = np.full(tiles, low, dtype=np.uint8)
            proto = assemble(modes)
            count = min(tiles, max(0, (budget-len(proto))//32))
            if len(proto) > budget:
                continue
            gain = self.items[low]["error"]-self.items[high]["error"]
            order = np.argsort(-gain, kind="stable")
            count = min(count, int(np.sum(gain > 0)))
            modes[order[:count]] = high
            payload = assemble(modes)
            # JSON decimal length fields can change when section sizes grow.
            while len(payload) > budget and count:
                count -= 1
                modes[order[count]] = low
                payload = assemble(modes)
            if len(payload) > budget:
                continue
            objective = float(np.where(modes == low, self.items[low]["error"], self.items[high]["error"]).sum())
            options.append((objective, payload, dict(modes={str(low): int(tiles-count), str(high): int(count)},
                          assignment="exact within this adjacent-mode pair; minimum over feasible adjacent pairs", bytes=len(payload))))
        # A uniform mode must also be allowed to use its smaller fixed-format
        # header. Charging a mode byte per tile when no mask is needed can force
        # avoidable1bit downgrades and handicap small globally shared factors.
        for bits, entry in self.items.items():
            if bits and len(entry["payload"])<=budget:
                options.append((float(entry["error"].sum()),entry["payload"],dict(modes={str(bits):tiles},
                    assignment="fixed-rate stream; no unnecessary mode mask",bytes=len(entry["payload"]))))
        if not options:
            payload = frame(dict(codec="zero", shape=list(self.x.shape)), [])
            if len(payload) > budget:
                raise ValueError("budget smaller than zero header")
            return payload, dict(modes={"0": tiles}, assignment="all-zero")
        _, payload, info = min(options, key=lambda v:(v[0], len(v[1])))
        return payload, info


def encode_factors(u, s, vt, rank, precision, balance=True):
    a = u[:, :rank]*np.sqrt(s[:rank])[None]
    b = np.sqrt(s[:rank])[:, None]*vt[:rank]
    if balance and rank:
        # Equalize column/row maxima before rounding; gauge is source fitted.
        gauge = np.sqrt(np.maximum(abs(b).max(1), 1e-30)/np.maximum(abs(a).max(0), 1e-30))
        a, b = a*gauge[None], b/gauge[:, None]
    meta = dict(codec="global-factors", shape=[u.shape[0], vt.shape[1]], rank=rank,
                precision=precision, product="fp64-accumulated-to-fp32")
    if precision == "fp16":
        return frame(meta, [a.astype("<f2").tobytes(), b.astype("<f2").tobytes()])
    bits = int(precision[3:])
    qmax = (1 << (bits-1))-1
    chunks = []
    for i, value in enumerate((a, b)):
        scale = np.maximum(abs(value).max(0 if i == 0 else 1)/qmax, 2**-126).astype("<f4")
        scaled = value/(scale[None] if i == 0 else scale[:, None])
        q = np.clip(np.rint(scaled), -qmax, qmax).astype(np.int32)
        chunks.extend([scale.tobytes(), pack_indices(q+(1 << (bits-1)), bits)])
    return frame(meta, chunks)


def hybrid(factor, residual):
    shape = unframe(factor)[0]["shape"]
    return frame(dict(codec="global-hybrid", shape=shape), [factor, residual])


@torch.no_grad()
def svd(x, rank=256, seed=323500, iterations=6):
    torch.manual_seed(seed)
    value = torch.from_numpy(np.asarray(x, dtype=np.float32)).cuda()
    if max(x.shape) <= 2048:
        u, s, vt = torch.linalg.svd(value.double(), full_matrices=False)
        r = min(rank, len(s))
        return u[:, :r].cpu().numpy(), s[:r].cpu().numpy(), vt[:r].cpu().numpy()
    q = min(rank+24, min(x.shape))
    u, s, v = torch.svd_lowrank(value, q=q, niter=iterations)
    return u[:, :rank].cpu().numpy().astype(np.float64), s[:rank].cpu().numpy().astype(np.float64), v[:, :rank].T.cpu().numpy().astype(np.float64)
