"""Source generation and counterfactuals; no compression implementations."""

import numpy as np
from scipy.linalg import hadamard


CONTROL_SEEDS = (320101, 320102, 320103)


def gf_mul(a, b):
    result = 0
    for _ in range(4):
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
        if a & 16:
            a ^= 0x13
    return result


def gf_support():
    return np.array([(u, v, u ^ v, u ^ gf_mul(2, v))
                     for u in range(16) for v in range(16)], dtype=np.uint8)


def synthetic(name, seed, shape=(256, 256)):
    rng = np.random.default_rng(seed)
    m, n = shape
    info = dict(name=name, seed=seed, shape=list(shape))
    if name == "iid":
        x = rng.normal(size=shape)
    elif name == "hetero":
        scales = np.where(np.arange(m) < m // 2, 1., 4.)
        x = rng.normal(size=shape) * scales[:, None]
        info["known_row_scales"] = scales.tolist()
    elif name.startswith("ar-"):
        rho = float(name[3:])
        z = rng.normal(size=shape)
        x = z.copy()
        for j in range(1, n):
            x[:, j] = rho * x[:, j - 1] + np.sqrt(1 - rho*rho) * z[:, j]
        info["rho"] = rho
    elif name.startswith("subspace-"):
        noise = .1 if name.endswith("-noisy") else 0.
        d = 16
        rank = int(name.split("-")[1])
        basis = hadamard(d).astype(np.float64)[:, :rank] / np.sqrt(d)
        z = rng.normal(size=(m*n//d, rank)) * np.sqrt(d/rank)
        x = (z @ basis.T + noise*rng.normal(size=(len(z), d))).reshape(shape)
        info.update(rank=rank, dimension=d, noise_std=noise, fixed_basis="Sylvester Hadamard")
    elif name.startswith("rank-"):
        rank = int(name.split("-")[1])
        a = rng.integers(-3, 4, (m, rank), dtype=np.int8)
        b = rng.integers(-3, 4, (rank, n), dtype=np.int8)
        x = (a.astype(np.int32) @ b.astype(np.int32)).astype(np.float64)
        info.update(rank=rank, factors_a=a.tolist(), factors_b=b.tolist())
        if name.endswith("-noisy"):
            noise = rng.normal(size=shape) * np.sqrt(np.mean(x*x)) * .1
            x += noise
            info["relative_noise_std"] = .1
    elif name == "gf16":
        ids = rng.integers(0, 256, m*n//4)
        x = (gf_support()[ids].astype(np.float64) - 7.5).reshape(shape)
        info["polynomial"] = "x^4+x+1"
    elif name.startswith("tilecopy"):
        tiles = rng.integers(0, 16, (m*n//512, 256), dtype=np.uint8)
        x = (np.repeat(tiles, 2, axis=0).astype(np.float64) - 7.5).reshape(shape)
        if name.endswith("-noisy"):
            x += rng.normal(size=shape) * .25
        if name.endswith("-random-layout"):
            order = rng.permutation(x.size//256)
            x = x.reshape(-1, 256)[order].reshape(shape)
            info["layout_permutation"] = order.tolist()
    else:
        raise ValueError(name)
    return np.asarray(x, dtype=np.float32), info


def counterfactual(x, kind, seed):
    """Return transformed source plus exact coordinate map or generated-source metadata."""
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    m, n = x.shape
    indices = np.arange(x.size, dtype=np.int32).reshape(x.shape)
    if kind == "original":
        return x.copy(), dict(kind=kind, seed=seed)
    if kind == "global":
        order = rng.permutation(x.size).astype(np.int32).reshape(x.shape)
    elif kind == "within-row":
        order = np.take_along_axis(indices, np.argsort(rng.random(x.shape), axis=1), axis=1)
    elif kind == "within-column":
        order = np.take_along_axis(indices, np.argsort(rng.random(x.shape), axis=0), axis=0)
    elif kind == "common-rows-columns":
        # Column relabeling agrees across disjoint row bands of different heights.
        columns = np.random.default_rng(seed+320007).permutation(n)
        order = indices[rng.permutation(m)][:, columns]
    elif kind == "tiles":
        if x.size % 256:
            raise ValueError("tile permutation requires complete 256-element row-major tiles")
        order = indices.reshape(-1, 256)[rng.permutation(x.size//256)].reshape(x.shape)
    elif kind == "signs":
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=x.shape)
        return (np.abs(x)*signs).astype(x.dtype), dict(kind=kind, seed=seed, signs=signs)
    elif kind == "iid-matched":
        y = rng.normal(x.mean(dtype=np.float64), x.std(dtype=np.float64), x.shape)
        return y.astype(np.float32), dict(kind=kind, seed=seed, adaptation="matrix moments")
    elif kind == "hetero-matched":
        # Multiplicative row/column second moment model; not exact covariance matching.
        row = np.mean(x.astype(np.float64)**2, axis=1)
        col = np.mean(x.astype(np.float64)**2, axis=0)
        energy = float(row.mean())
        scale = np.sqrt(row[:, None]*col[None, :]/max(energy, 1e-300))
        return (rng.normal(size=x.shape)*scale).astype(np.float32), dict(
            kind=kind, seed=seed, adaptation="matrix row/column uncentered second moments",
            row_second_moment=row, column_second_moment=col)
    else:
        raise ValueError(kind)
    return x.ravel()[order].copy(), dict(kind=kind, seed=seed, indices=order,
                                        inverse=np.argsort(order.ravel()).astype(np.int32))


def covariance_control(train, shape, seed, dimension=16, shrinkage=.1):
    """Disjoint-region fitted vector covariance, not full-matrix covariance."""
    vectors = np.asarray(train, dtype=np.float64).reshape(-1, dimension)
    mean = vectors.mean(0)
    cov = np.cov(vectors, rowvar=False)
    cov = (1-shrinkage)*cov + shrinkage*np.diag(np.diag(cov))
    eigen, basis = np.linalg.eigh(cov)
    factor = basis*np.sqrt(np.maximum(eigen, 0))
    z = np.random.default_rng(seed).normal(size=(np.prod(shape)//dimension, dimension))
    out = (z@factor.T+mean).reshape(shape).astype(np.float32)
    return out, dict(seed=seed, dimension=dimension, shrinkage=shrinkage,
                     covariance=cov, mean=mean, realized_covariance=np.cov(out.reshape(-1, dimension), rowvar=False))


def waterfill(eigenvalues, rate):
    values = np.maximum(np.asarray(eigenvalues, dtype=np.float64), 0)
    if not values.max():
        return 0.
    if rate == 0:
        return float(values.mean())
    lo, hi = -100., float(np.log2(values.max()))
    for _ in range(160):
        mid = (lo+hi)/2
        achieved = np.maximum(0, np.log2(np.maximum(values, 1e-300))-mid).mean()/2
        if achieved > rate:
            lo = mid
        else:
            hi = mid
    return float(np.minimum(values, 2**hi).mean())
