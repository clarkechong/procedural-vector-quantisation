"""Bounded encoders; every fitted decoder parameter is included in returned bytes."""

import math
import time

import numpy as np
from scipy.special import ndtr
import torch

from experiments.reference.qtip.batched_trellis import quantize
from experiments.reference.qtip.tailbite import pack_path
from experiments.structure.decoder import (decode, frame, ledger, pack_indices, state_map, transform)


def checked(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("finite nonempty matrix required")
    return x


def groups(x, group):
    count = x.size
    return np.pad(x.ravel(), (0, (-count) % group)).reshape(-1, group)


def gaussian_levels(bits):
    if bits == 0:
        return np.array([0.], dtype=np.float32)
    from scipy.special import ndtri
    k = 1 << bits
    levels = ndtri((np.arange(k)+.5)/k)
    for _ in range(80):
        boundaries = np.r_[-np.inf, (levels[:-1]+levels[1:])/2, np.inf]
        density = np.exp(-boundaries**2/2)/np.sqrt(2*np.pi)
        updated = (density[:-1]-density[1:])/np.diff(ndtr(boundaries))
        if np.max(np.abs(updated-levels)) < 1e-10:
            break
        levels = updated
    return levels.astype(np.float32)


def scalar(x, bits=2, group=256, learned=False, symmetric=False, geometry="native"):
    x = checked(x)
    target = transform(x, geometry)
    group = int(group)
    data = groups(target, group)
    if symmetric and bits > 1:
        q = (1 << (bits-1))-1
        levels = np.r_[np.arange(-q, q+1), q].astype(np.float32)
        levels /= np.sqrt(np.mean(levels**2))
    else:
        levels = gaussian_levels(bits)
    scales = np.sqrt(np.mean(data.astype(np.float64)**2, axis=1)).astype(np.float32)
    scales = np.maximum(scales, np.float32(2**-24))
    best = None
    for _ in range(6):
        # FP16 serialized scale and levels used for assignments and objectives.
        scales = np.clip(scales, 2**-24, 65504).astype(np.float16).astype(np.float32)
        levels = levels.astype(np.float16).astype(np.float32)
        with np.errstate(over="ignore"):
            deployed_levels = (levels[None, :]*scales[:, None]).astype(np.float16).astype(np.float32)
        # Assign to actual rounded decoder outputs, not pre-rounding thresholds.
        boundaries = (deployed_levels[:, :-1]+deployed_levels[:, 1:])/2
        ids = np.zeros(data.shape, dtype=np.int32)
        for j in range(boundaries.shape[1]):
            ids += data > boundaries[:, j, None]
        restored = np.take_along_axis(deployed_levels, ids, axis=1)
        score = float(np.sum((data.astype(np.float64)-restored)**2))
        if best is None or score < best[0]:
            best = (score, levels.copy(), scales.copy(), ids.copy())
        assigned = levels[ids]
        scales = (np.sum(data.astype(np.float64)*assigned, axis=1) /
                  np.maximum(np.sum(assigned.astype(np.float64)**2, axis=1), 1e-30)).astype(np.float32)
        scales = np.maximum(scales, np.float32(2**-24))
        if learned:
            z = (data/scales[:, None]).ravel()
            counts = np.bincount(ids.ravel(), minlength=len(levels))
            totals = np.bincount(ids.ravel(), weights=z, minlength=len(levels))
            levels = np.where(counts > 0, totals/np.maximum(counts, 1), levels).astype(np.float32)
            levels.sort()
    _, levels, scales, ids = best
    return frame(dict(codec="scalar", shape=list(x.shape), bits=bits, group=group, geometry=geometry,
                      learned=learned, symmetric=symmetric),
                 [levels.astype("<f2").tobytes(), scales.astype("<f2").tobytes(), pack_indices(ids, bits)])


@torch.no_grad()
def nearest(data, table, batch=16384):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    table_t = torch.as_tensor(table, dtype=torch.float32, device=device)
    norm = table_t.square().sum(1)
    ids = []
    for start in range(0, len(data), batch):
        block = torch.as_tensor(data[start:start+batch], dtype=torch.float32, device=device)
        distance = block.square().sum(1)[:, None] + norm[None] - 2*block@table_t.T
        ids.append(distance.argmin(1).cpu().numpy())
    return np.concatenate(ids)


def fit_vq(train, d=4, k=256, seed=320400, iterations=15, initializations=2):
    values = groups(checked(train), d)
    rng = np.random.default_rng(seed)
    if len(values) > 32768:
        values = values[rng.choice(len(values), 32768, replace=False)]
    best, trials = None, []
    for init in range(initializations):
        table = values[rng.choice(len(values), k, replace=len(values) < k)].copy()
        for _ in range(iterations):
            ids = nearest(values, table)
            counts = np.bincount(ids, minlength=k)
            updated = np.stack([np.bincount(ids, weights=values[:, j], minlength=k)
                                for j in range(d)], axis=1)
            table = (updated/np.maximum(counts[:, None], 1)).astype(np.float32)
            dead = counts == 0
            table[dead] = values[rng.integers(0, len(values), dead.sum())]
        table = table.astype(np.float16).astype(np.float32)
        ids = nearest(values, table)
        sse = float(np.sum((values.astype(np.float64)-table[ids])**2))
        trials.append(dict(init=init, training_sse=sse, dead_centroids=int(np.sum(np.bincount(ids, minlength=k) == 0))))
        if best is None or sse < best[0]:
            best = (sse, table.copy())
    return best[1], dict(d=d, k=k, seed=seed, iterations=iterations, initializations=initializations,
                          training_vectors=len(values), trials=trials)


def vq(x, table=None, d=4, k=256, seed=320400):
    x = checked(x)
    if table is None:
        table, _ = fit_vq(x, d, k, seed)
    table = np.asarray(table, dtype=np.float16).astype(np.float32)
    ids = nearest(groups(x, d), table)
    return frame(dict(codec="vq", shape=list(x.shape), d=d, k=k),
                 [table.astype("<f2").tobytes(), pack_indices(ids, int(np.log2(k)))])


def trellis_frame(shape, scales, packed, spec, stride=2, strides=None, geometry="native"):
    meta = dict(codec="trellis", shape=list(shape), stride=stride, map=spec, geometry=geometry)
    sections = [np.asarray(scales, dtype="<f2").tobytes()]
    if strides is not None:
        meta["mixed"] = True
        sections.append(np.asarray(strides, dtype=np.uint8).tobytes())
    sections.append(packed)
    return frame(meta, sections)


@torch.no_grad()
def trellis(x, spec="1mad", stride=2, geometry="native", multipliers=(.9, 1., 1.1), batch=512):
    x = checked(x)
    target = transform(x, geometry)
    data = groups(target, 256)
    rms = np.sqrt(np.mean(data.astype(np.float64)**2, axis=1))
    base = np.maximum(rms, 2**-24).astype(np.float32)
    mapping = state_map(spec)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    solver = quantize
    if device == "cuda":
        from experiments.structure.fast_trellis import quantize as solver
    map_t = torch.from_numpy(mapping.copy()).to(device)
    best_error = np.full(len(data), np.inf)
    best_path = np.empty((len(data), 256), dtype=np.int32)
    best_scale = np.empty(len(data), dtype=np.float16)
    multipliers = np.asarray(multipliers, dtype=np.float32)
    # Batch the same independent optimization tasks, including scale choices.
    # The DP, path tie-breaking, objective and serialized result remain unchanged.
    for start in range(0, len(data)*len(multipliers), batch):
        task = np.arange(start, min(start+batch, len(data)*len(multipliers)))
        source, candidate = task % len(data), task // len(data)
        scales = np.maximum((base[source]*multipliers[candidate]).astype(np.float16), np.float16(2**-24))
        normalized = data[source]/scales[:, None].astype(np.float32)
        values, paths = solver(torch.from_numpy(normalized).to(device), map_t, stride=stride)
        decoded = (values.cpu().numpy()*scales[:, None].astype(np.float32)).astype(np.float16)
        error = np.sum((decoded.astype(np.float64)-data[source])**2, axis=1)
        paths = paths.cpu().numpy()
        for variant in np.unique(candidate):
            positions = np.flatnonzero(candidate == variant)
            ids = source[positions]
            improved = error[positions] < best_error[ids]
            chosen, ids = positions[improved], ids[improved]
            best_error[ids] = error[chosen]
            best_path[ids] = paths[chosen]
            best_scale[ids] = scales[chosen]
    # Validate every path before emitting its circular seed bits.
    lowmask = (1 << (16-stride))-1
    for start in range(0, len(best_path), 4096):
        path = best_path[start:start+4096]
        if not np.all((path[:, 1:] >> stride) == (path[:, :-1] & lowmask)) or not np.all(
                (path[:, 0] >> stride) == (path[:, -1] & lowmask)):
            raise AssertionError("accelerated path does not close or has an invalid transition")
    # Top stride bits of each circular state are exactly the stored seed bits.
    packed = b"".join(pack_indices(best_path[start:start+4096] >> (16-stride), stride)
                      for start in range(0, len(data), 4096))
    return trellis_frame(x.shape, best_scale, packed, spec, stride, geometry=geometry)


def lowrank_factors(x, max_rank=32, seed=320500):
    x = checked(x)
    rank = min(max_rank, min(x.shape))
    if max(x.shape) <= 2048:
        u, s, vt = np.linalg.svd(x.astype(np.float64), full_matrices=False)
        return u[:, :rank], s[:rank], vt[:rank], s
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    u, s, v = torch.svd_lowrank(torch.from_numpy(x).to(device), q=min(rank+8, min(x.shape)), niter=3)
    return u[:, :rank].cpu().numpy(), s[:rank].cpu().numpy(), v[:, :rank].T.cpu().numpy(), None


def lowrank(x, rank=1, spec="1mad", cap=2.08, factors=None):
    x = checked(x)
    if rank == 0:
        return trellis(x, spec)
    u, s, vt, _ = lowrank_factors(x, rank) if factors is None else factors
    a = (u[:, :rank]*np.sqrt(s[:rank])).astype(np.float16)
    b = (np.sqrt(s[:rank])[:, None]*vt[:rank]).astype(np.float16)
    reconstructed = a.astype(np.float32)@b.astype(np.float32)
    residual = x-reconstructed
    two = trellis(residual, spec)
    from experiments.structure.decoder import unframe
    meta, chunks, _ = unframe(two)
    tile_count = (x.size+255)//256
    scales = np.frombuffer(chunks[0], "<f2").copy()
    strides = np.full(tile_count, 2, dtype=np.uint8)
    # Actual serialized mixed-rate construction, not interpolation or artificial padding.
    packed_two = chunks[1]
    def assemble(stream, scales):
        inner = trellis_frame(x.shape, scales, stream, spec, strides=strides)
        return frame(dict(codec="lowrank", shape=list(x.shape), rank=rank, cap=cap),
                     [a.astype("<f2").tobytes(), b.astype("<f2").tobytes(), inner])
    prototype = assemble(packed_two, scales)
    lower = max(0, math.ceil((len(prototype)-math.floor(cap*x.size/8))/32))
    lower = min(lower, tile_count)
    if lower:
        energy = np.sum(groups(residual, 256).astype(np.float64)**2, axis=1)
        selected = np.argsort(energy, kind="stable")[:lower]
        one = trellis(groups(residual, 256)[selected], spec, stride=1)
        _, one_chunks, _ = unframe(one)
        one_scale = np.frombuffer(one_chunks[0], "<f2")
        alternate = {int(index): one_chunks[1][j*32:(j+1)*32] for j, index in enumerate(selected)}
        scales[selected] = one_scale
        strides[selected] = 1
        stream = b"".join(alternate.get(i, packed_two[i*64:(i+1)*64]) for i in range(tile_count))
    else:
        stream = packed_two
    return assemble(stream, scales)


def predictive(x, alpha, reset=4, spec="1mad", residual="trellis"):
    x = checked(x)
    if x.size % 256:
        raise ValueError("predictor requires complete 256-value tiles")
    tiles = x.reshape(-1, 256)
    chains = (len(tiles)+reset-1)//reset
    previous = np.zeros((chains, 256), dtype=np.float32)
    residual_values = np.zeros_like(tiles)
    inner_streams = {}
    # No teacher forcing: only the rounded reconstruction feeds subsequent steps.
    for step in range(reset):
        ids = np.arange(chains)*reset+step
        valid = ids < len(tiles)
        ids = ids[valid]
        if not len(ids):
            break
        target = tiles[ids]-np.float32(alpha)*previous[valid]
        inner = trellis(target, spec) if residual == "trellis" else scalar(target)
        restored = decode(inner).astype(np.float32)
        residual_values[ids] = restored
        previous[valid] = (np.float32(alpha)*previous[valid]+restored).astype(np.float16).astype(np.float32)
        inner_streams[step] = (ids, inner)
    # Assemble existing residual payloads, without re-encoding on true predecessor context.
    from experiments.structure.decoder import unframe, indices
    if residual == "trellis":
        scales = np.empty(len(tiles), dtype=np.float16)
        streams = [None]*len(tiles)
        for ids, inner in inner_streams.values():
            _, chunks, _ = unframe(inner)
            scales[ids] = np.frombuffer(chunks[0], "<f2")
            for j, index in enumerate(ids):
                streams[index] = chunks[1][j*64:(j+1)*64]
        inner = trellis_frame(x.shape, scales, b"".join(streams), spec)
    else:
        # Scalar is only a planted-case diagnostic; its exact restored residuals are serialized.
        inner = frame(dict(codec="identity", shape=list(x.shape), dtype="<f2"),
                      [residual_values.astype("<f2").tobytes()])
    return frame(dict(codec="predict", shape=list(x.shape), reset=reset, alpha=float(np.float32(alpha))), [inner])


def fit_predictor(train):
    tiles = groups(checked(train), 256).astype(np.float64)
    a, b = tiles[:-1], tiles[1:]
    value = np.sum(a*b)/max(np.sum(a*a), 1e-300)
    return float(np.float16(np.clip(value, -.99, .99)))


def fit_klt(train, d=16):
    values = groups(checked(train), d).astype(np.float64)
    mean = values.mean(0)
    eigen, basis = np.linalg.eigh(np.cov(values, rowvar=False))
    return basis[:, ::-1].astype(np.float32), mean.astype(np.float32), eigen[::-1]


def allocated(x, eigenvalues, bit_sum=32):
    x = checked(x)
    d = len(eigenvalues)
    values = x.reshape(-1, d)
    allocation = np.zeros(d, dtype=np.int32)
    for _ in range(bit_sum):
        benefits = np.asarray(eigenvalues)*np.exp2(-2*allocation)
        benefits[allocation >= 6] = -np.inf
        allocation[int(benefits.argmax())] += 1
    scales = np.maximum(np.sqrt(np.mean(values.astype(np.float64)**2, axis=0)), 2**-24).astype(np.float16)
    tables, streams = [], []
    for j, bits in enumerate(allocation):
        levels = gaussian_levels(int(bits)).astype(np.float16).astype(np.float32)
        normalized = values[:, j]/np.float32(scales[j])
        ids = np.searchsorted((levels[:-1]+levels[1:])/2, normalized)
        tables.append(levels.astype("<f2").tobytes())
        streams.append(pack_indices(ids, int(bits)))
    return frame(dict(codec="allocated", shape=list(x.shape), d=d, allocation=allocation.tolist()),
                 [scales.astype("<f2").tobytes(), b"".join(tables), *streams])


def klt(x, basis, mean, bits=2, group=256, eigenvalues=None, cap=2.08):
    x = checked(x)
    d = len(mean)
    if x.size % d:
        raise ValueError("KLT requires complete vectors")
    transformed = ((x.reshape(-1, d)-mean)@basis).astype(np.float32).reshape(x.shape)
    def assemble(inner):
        return frame(dict(codec="klt", shape=list(x.shape), d=d),
                     [np.asarray(basis, dtype="<f4").tobytes(), np.asarray(mean, dtype="<f4").tobytes(), inner])
    if eigenvalues is None:
        return assemble(scalar(transformed, bits=bits, group=group))
    bit_sum = bits*d
    result = assemble(allocated(transformed, eigenvalues, bit_sum))
    while len(result)*8/x.size > cap and bit_sum > 0:
        bit_sum -= 1
        result = assemble(allocated(transformed, eigenvalues, bit_sum))
    return result


def metrics(x, restored):
    x = np.asarray(x, dtype=np.float64)
    delta = np.asarray(restored, dtype=np.float64)-x
    squared = delta**2
    sse, energy = float(squared.sum()), float(np.sum(x*x))
    centered = float(np.sum((x-x.mean())**2))
    row_energy = np.sum(x*x, axis=1)
    row_nmse = np.divide(squared.sum(1), row_energy, out=np.full(len(x), np.nan), where=row_energy != 0)
    defined = row_nmse[np.isfinite(row_nmse)]
    return dict(sse=sse, energy=energy, nmse=sse/energy if energy else None,
                mse=sse/x.size, centered_variance_nmse=sse/centered if centered else None,
                max_abs_error=float(np.abs(delta).max()), p99_abs_error=float(np.quantile(np.abs(delta), .99)),
                row_nmse_median=float(np.median(defined)) if len(defined) else None,
                row_nmse_p95=float(np.quantile(defined, .95)) if len(defined) else None,
                row_nmse=row_nmse, row_sse=squared.sum(1), row_energy=row_energy)
