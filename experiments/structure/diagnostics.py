"""FP64 descriptive diagnostics; these are not rate bounds or deployable codecs."""

import numpy as np


def correlation(a, b):
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    a, b = a-a.mean(), b-b.mean()
    denominator = float(np.sqrt(np.sum(a*a)*np.sum(b*b)))
    return dict(centered_correlation=float(a@b/denominator) if denominator else None,
                pairs=len(a), variance_a=float(np.mean(a*a)), variance_b=float(np.mean(b*b)))


def diagnose(x, train):
    x, train = np.asarray(x, dtype=np.float64), np.asarray(train, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x*x)))
    normalized = dict(raw=x, global_rms=x/max(rms, 1e-300),
                      row_rms=x/np.maximum(np.sqrt(np.mean(x*x, axis=1, keepdims=True)), 1e-300),
                      column_rms=x/np.maximum(np.sqrt(np.mean(x*x, axis=0, keepdims=True)), 1e-300))
    tiles = x.reshape(-1, 256)
    normalized["block_rms"] = (tiles/np.maximum(np.sqrt(np.mean(tiles*tiles, axis=1, keepdims=True)), 1e-300)).reshape(x.shape)
    lags = {}
    for geometry, z in normalized.items():
        lags[geometry] = {}
        for axis in (0, 1):
            for lag in (1, 2, 4, 16):
                if z.shape[axis] <= lag:
                    continue
                a, b = (z[:-lag], z[lag:]) if axis == 0 else (z[:, :-lag], z[:, lag:])
                lags[geometry][f"axis{axis}-lag{lag}"] = correlation(a, b)
    singular = np.linalg.svd(x, compute_uv=False)
    squared = singular**2
    centered_vectors = x.reshape(-1, 16)
    train_vectors = train.reshape(-1, 16)
    train_cov = np.cov(train_vectors, rowvar=False)
    eigen, basis = np.linalg.eigh(train_cov)
    heldout_cov = np.cov(centered_vectors, rowvar=False)
    heldout_eigen = np.linalg.eigvalsh(heldout_cov)
    # Held-out linear neighbor diagnostics use true available neighbors. They are not codecs.
    predictors = {}
    for axis in (0, 1):
        a, b = (train[:-1], train[1:]) if axis == 0 else (train[:, :-1], train[:, 1:])
        ma, mb = float(a.mean()), float(b.mean())
        slope = float(np.sum((a-ma)*(b-mb))/max(np.sum((a-ma)**2), 1e-300))
        ta, tb = (x[:-1], x[1:]) if axis == 0 else (x[:, :-1], x[:, 1:])
        baseline = float(np.sum((tb-mb)**2))
        error = float(np.sum((tb-(slope*(ta-ma)+mb))**2))
        predictors[f"axis{axis}"] = dict(slope=slope, training_pairs=a.size, test_pairs=ta.size,
                                         baseline_sse=baseline, predictor_sse=error,
                                         relative_gain=(baseline-error)/baseline if baseline else None,
                                         access="true previous neighbor; statistical diagnostic, not compression")
    total = float(squared.sum())
    return dict(shape=list(x.shape), mean=float(x.mean()), rms=rms, std=float(x.std()),
                absolute_quantiles=np.quantile(np.abs(x), [.5, .9, .99, .999, 1]).tolist(),
                row_rms_quantiles=np.quantile(np.sqrt(np.mean(x*x, 1)), [0, .25, .5, .75, 1]).tolist(),
                column_rms_quantiles=np.quantile(np.sqrt(np.mean(x*x, 0)), [0, .25, .5, .75, 1]).tolist(),
                lagged=lags, singular_values=singular.tolist(),
                stable_rank=total/squared[0] if squared[0] else None,
                rank_energy={str(r): float(squared[:r].sum()/total) if total else None for r in (1, 2, 4, 8, 16, 32)},
                covariance=dict(dimension=16, training_vectors=len(train_vectors), heldout_vectors=len(centered_vectors),
                                training_eigenvalues=eigen.tolist(), heldout_eigenvalues=heldout_eigen.tolist(),
                                effective_dimension=float(heldout_eigen.sum()**2/np.sum(heldout_eigen**2)),
                                training_basis_heldout_diagonal=np.diag(basis.T@heldout_cov@basis).tolist(),
                                kind="centered weight covariance; not activation H"),
                heldout_predictors=predictors,
                scale_normalization="oracle descriptive only; no operational bits inferred")
