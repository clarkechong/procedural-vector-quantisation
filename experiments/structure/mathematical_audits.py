"""Canonical bytes, exact small circular optima, true-covariance RD and scale grids."""

import argparse
from pathlib import Path

import numpy as np

from experiments.reference.qtip.tailbite import quantize
from experiments.structure import codecs
from experiments.structure.decoder import decode, frame, unframe
from experiments.structure.sources import waterfill
from experiments.structure.study import array_sha, dump


def run(out):
    dest = out/"fixtures"
    payload = frame(dict(codec="scalar", shape=[1, 4], bits=2, group=4, geometry="native"),
        [np.array([-1, 0, 1, 2], dtype="<f2").tobytes(), np.array([.5], dtype="<f2").tobytes(), b"\x1b"])
    np.testing.assert_array_equal(decode(payload), [[-.5, 0, .5, 1]])
    (dest/"canonical-scalar.bin").write_bytes(payload)
    dump(dest/"canonical-bytes.json", dict(field_order="MSB first indices; little-endian FP16 descriptors",
        two_bit_indices_hex="1b", indices=[0, 1, 2, 3], one_bit_indices_hex="a0", one_bit_indices=[1, 0, 1],
        one_bit_padding_bits=5, decoded=[[-.5, 0, .5, 1]], decoded_sha256=array_sha(decode(payload))))
    bits = (np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1
    paths = np.stack([sum(bits[:, (i+j) % 8] << (3-j) for j in range(4)) for i in range(8)], axis=1)
    for seed, name in ((320010, "tiny-circular-oracle"), (320012, "tiny-circular-counterexample")):
        rng = np.random.default_rng(seed)
        mapping = rng.normal(size=16).astype(np.float32)
        target = rng.normal(size=8).astype(np.float16).astype(np.float32)
        sse = np.sum((mapping[paths].astype(np.float64)-target)**2, axis=1)
        output, path = quantize(target, mapping, state_bits=4, stride=1)
        achieved, exact = float(np.sum((output.astype(np.float64)-target)**2)), float(sse.min())
        dump(dest/f"{name}.json", dict(state_bits=4, stride=1, length=8, source_seed=seed, target=target,
            mapping=mapping, enumerated_bitstrings=256, best_seed_byte_hex=f"{int(sse.argmin()):02x}",
            exact_minimum_sse=exact, two_pass_sse=achieved, excess_sse=achieved-exact, two_pass_path=path,
            scope="fixed verification fixtures; counterexample intentionally demonstrates non-optimality"))
    rows = []
    for rho in (0., .5, .9, .99):
        for dimension in (16, 256):
            covariance = rho**np.abs(np.arange(dimension)[:, None]-np.arange(dimension))
            eigen = np.linalg.eigvalsh(covariance)
            rows.append(dict(rho=rho, dimension=dimension, rates=[0, .5, 1, 2, 3, 4],
                ideal_mse=[waterfill(eigen, r) for r in (0, .5, 1, 2, 3, 4)],
                true_covariance_formula="rho**abs(i-j)", basis_cost="uncharged Gaussian ensemble oracle, not an achieved codec",
                interpretation="16D block marginal" if dimension == 16 else "entire256D source row"))
    dump(dest/"known-source-waterfilling.json", rows)
    rows = []
    for seed in range(320700, 320705):
        x = np.random.default_rng(seed).normal(size=(16, 256)).astype(np.float32)
        for learned in (False, True):
            payload = codecs.scalar(x, learned=learned)
            _, chunks, _ = unframe(payload)
            levels = np.frombuffer(chunks[0], "<f2").astype(np.float32)
            actual = np.sum((x.astype(np.float64)-decode(payload))**2, axis=1)
            best = np.full(16, np.inf)
            rms = np.sqrt(np.mean(x.astype(np.float64)**2, axis=1))
            for factor in np.geomspace(.25, 4, 401):
                scales = (rms*factor).astype(np.float16).astype(np.float32)
                table = (scales[:, None]*levels).astype(np.float16).astype(np.float64)
                error = ((x[:, :, None].astype(np.float64)-table[:, None, :])**2).min(2).sum(1)
                best = np.minimum(best, error)
            rows.append(dict(seed=seed, learned_levels=learned, groups=16, group_size=256, grid_points=401,
                grid_range_rms=[.25, 4], serialized_scale_precision="FP16", actual_sse=actual, grid_min_sse=best,
                relative_excess=(actual-best)/best, scope="independent fixed-final-level scale grid; not a globally optimal joint fit"))
    dump(dest/"scalar-scale-grid-audit.json", rows)
    print("PASS canonical bytes, circular counterexample, true-covariance oracles and independent scalar grids")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
