import itertools
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from experiments.reference.qtip.batched_trellis import quantize
from experiments.reference.qtip.tailbite import viterbi, pack_path, quantize as cpu_circular
from experiments.structure import codecs
from experiments.structure.decoder import (circular_states, decode, frame, indices, ledger,
                                            pack_indices, state_map, transform, unframe)
from experiments.structure.sources import counterfactual, gf_support, synthetic, waterfill


class StructureCompressionTest(unittest.TestCase):
    def test_raw_and_normalized_maps_have_separate_scales(self):
        raw, normalized = state_map("3inst-raw"), state_map("3inst-normalized")
        self.assertAlmostEqual(float(np.sqrt(np.mean(normalized.astype(np.float64)**2))), 1, places=6)
        self.assertGreater(float(np.sqrt(np.mean(raw.astype(np.float64)**2))), 1.2)

    def test_fp16_range_and_vq_nearest_reference(self):
        x = np.array([[65504, -65504, 0., -0.]], dtype=np.float32)
        for bits in (1, 2, 3, 4):
            restored = decode(codecs.scalar(x, bits=bits, group=4))
            self.assertTrue(np.isfinite(restored).all())
            self.assertLessEqual(float(np.abs(restored).max()), 65504)
        rng = np.random.default_rng(320041)
        data, table = rng.normal(size=(129, 4)).astype(np.float32), rng.normal(size=(256, 4)).astype(np.float16).astype(np.float32)
        observed = codecs.nearest(data, table)
        expected = np.argmin(np.sum((data[:, None].astype(np.float64)-table[None])**2, axis=2), axis=1)
        np.testing.assert_array_equal(observed, expected)

    def test_canonical_bytes_padding_and_truncation(self):
        self.assertEqual(pack_indices([0, 1, 2, 3], 2), b"\x1b")
        self.assertEqual(pack_indices([1, 0, 1], 1), b"\xa0")
        np.testing.assert_array_equal(indices(b"\x1b", 4, 2), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            indices(b"\xa1", 3, 1)
        with self.assertRaises(ValueError):
            pack_indices([4], 2)
        payload = frame(dict(codec="zero", shape=[1, 4]), [])
        self.assertEqual(sum(ledger(payload)["bytes_by_category"].values()), len(payload))
        for bad in (payload[:3], payload[:-1], payload+b"x"):
            with self.assertRaises((ValueError, json.JSONDecodeError)):
                decode(bad)

    def test_identity_preserves_half_and_bfloat_signed_zero(self):
        for values, dtype in ((np.array([0, -0., 65504, -65504], dtype="<f2"), "<f2"),
                              (np.array([0, 0x8000, 0x3f80, 0xbf80], dtype="<u2"), "<u2")):
            payload = frame(dict(codec="identity", shape=[1, 4], dtype=dtype), [values.tobytes()])
            result = decode(payload)
            self.assertTrue(np.signbit(result[0, 1]))
            self.assertEqual(float(result[0, 2]), 65504 if dtype == "<f2" else 1)
        zero = codecs.metrics(np.zeros((2, 3)), np.zeros((2, 3)))
        self.assertEqual(zero["sse"], 0)
        self.assertIsNone(zero["nmse"])

    def test_scalar_boundary_shapes_constants_and_nonfinite(self):
        rng = np.random.default_rng(32)
        for x in (rng.normal(size=(3, 19)).astype(np.float32), np.zeros((3, 19)), np.full((3, 19), 1.5)):
            for bits in (1, 2, 3, 4):
                payload = codecs.scalar(x, bits=bits, group=16, learned=True)
                self.assertEqual(decode(payload).shape, x.shape)
                self.assertTrue(np.isfinite(decode(payload)).all())
                meta, chunks, _ = unframe(payload)
                ids = indices(chunks[2], 64, bits)
                levels = np.frombuffer(chunks[0], "<f2").astype(np.float64)
                scales = np.frombuffer(chunks[1], "<f2").astype(np.float64)
                expected = (levels[ids].reshape(4, 16)*scales[:, None]).astype(np.float16).ravel()[:57]
                np.testing.assert_array_equal(expected.reshape(3, 19), decode(payload))
                targets = np.pad(np.asarray(x, dtype=np.float64).ravel(), (0, 7)).reshape(4, 16)
                deployed = (scales[:, None]*levels).astype(np.float16).astype(np.float64)
                optimal = ((targets[:, :, None]-deployed[:, None, :])**2).min(2)
                achieved = (targets-(levels[ids].reshape(4, 16)*scales[:, None]).astype(np.float16))**2
                np.testing.assert_array_equal(achieved, optimal)
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                codecs.scalar(np.full((2, 3), value))

    def test_coordinate_controls_and_transforms(self):
        x = np.arange(32*64, dtype=np.float32).reshape(32, 64)/100
        energy = np.sum(x.astype(np.float64)**2)
        singular = np.linalg.svd(x.astype(np.float64), compute_uv=False)
        for kind in ("global", "within-row", "within-column", "common-rows-columns", "tiles"):
            y, info = counterfactual(x, kind, 32)
            np.testing.assert_array_equal(y.ravel()[info["inverse"]].reshape(x.shape), x)
            np.testing.assert_allclose(float(np.sum(y.astype(np.float64)**2)), energy, rtol=1e-14)
            if kind == "common-rows-columns":
                np.testing.assert_allclose(np.linalg.svd(y.astype(np.float64), compute_uv=False), singular, atol=1e-10)
            if kind == "within-row":
                np.testing.assert_array_equal(np.sort(y, axis=1), np.sort(x, axis=1))
            if kind == "within-column":
                np.testing.assert_array_equal(np.sort(y, axis=0), np.sort(x, axis=0))
        for kind in ("dct16", "rht16"):
            y = transform(x, kind)
            np.testing.assert_allclose(transform(y, kind, inverse=True), x, atol=2e-5)
            self.assertAlmostEqual(float(np.sum(y.astype(np.float64)**2))/energy, 1, places=6)
        with self.assertRaises(ValueError):
            transform(x[:, :-1], "rht16")
        # Fixed scalar table/scale groups follow whole tiles exactly, including SSE.
        y, _ = counterfactual(x, "tiles", 34)
        a, b = decode(codecs.scalar(x)), decode(codecs.scalar(y))
        self.assertEqual(codecs.metrics(x, a)["sse"], codecs.metrics(y, b)["sse"])

    def test_transform_fp64_reference_and_sign_controls(self):
        rng = np.random.default_rng(320042)
        x = rng.normal(size=(32, 32)).astype(np.float32)
        frequency, coordinate = np.arange(16)[:, None], np.arange(16)[None, :]
        basis = np.cos(np.pi*(2*coordinate+1)*frequency/32)*np.sqrt(2/16)
        basis[0] /= np.sqrt(2)
        np.testing.assert_allclose(basis@basis.T, np.eye(16), atol=4e-15)
        blocks = x.astype(np.float64).reshape(2, 16, 2, 16).transpose(0, 2, 1, 3)
        reference = (basis@blocks@basis.T).transpose(0, 2, 1, 3).reshape(32, 32)
        np.testing.assert_allclose(transform(x, "dct16"), reference, atol=8e-7)
        signed, info = counterfactual(x, "signs", 34)
        np.testing.assert_array_equal(np.abs(signed), np.abs(x))
        np.testing.assert_array_equal(signed*info["signs"], np.abs(x))
        train = rng.normal(size=(16, 32)).astype(np.float32)
        _, a = counterfactual(train, "common-rows-columns", 34)
        _, b = counterfactual(x, "common-rows-columns", 34)
        np.testing.assert_array_equal(a["indices"][0] % 32, b["indices"][0] % 32)

    def test_artifact_archiving_preserves_extracted_codec_bytes(self):
        from experiments.reporting.pack_structure_artifacts import pack
        from experiments.structure.storage import read_stream
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/"streams"
            path = root/"matrix"/"example.bin"
            path.parent.mkdir(parents=True)
            payload = codecs.scalar(np.arange(32, dtype=np.float32).reshape(2, 16))
            path.write_bytes(payload)
            pack(root)
            self.assertFalse(path.exists())
            self.assertEqual(read_stream(path), payload)
            np.testing.assert_array_equal(decode(read_stream(path)), decode(payload))

    def test_gf16_exact_pairwise_independence(self):
        table = gf_support()
        for a, b in itertools.combinations(range(4), 2):
            counts = np.bincount(table[:, a]*16+table[:, b].astype(np.int32), minlength=256)
            np.testing.assert_array_equal(counts, np.ones(256))
        x = (table.astype(np.float32)-7.5).reshape(16, 64)
        stream = frame(dict(codec="gf16", shape=list(x.shape)), [pack_indices(table[:, :2], 4)])
        np.testing.assert_array_equal(decode(stream), x)
        self.assertEqual(len(unframe(stream)[1][0])*8/x.size, 2)
        cov = np.cov((table.astype(np.float64)-7.5), rowvar=False, bias=True)
        np.testing.assert_allclose(cov-np.diag(np.diag(cov)), 0, atol=1e-12)
        ids = codecs.nearest(x.reshape(-1, 4), table.astype(np.float32)-7.5)
        np.testing.assert_array_equal((table.astype(np.float32)-7.5)[ids], x.reshape(-1, 4))

    def test_exact_rank_and_copy_fixtures(self):
        x, info = synthetic("rank-4", 32, (64, 64))
        a, b = np.array(info["factors_a"], dtype=np.int8), np.array(info["factors_b"], dtype=np.int8)
        payload = frame(dict(codec="int-factors", shape=list(x.shape), rank=4), [a.tobytes(), b.tobytes()])
        np.testing.assert_array_equal(decode(payload), x)
        self.assertEqual(sum(len(c) for c in unframe(payload)[1]), (64+64)*4)
        u, s, vt = np.linalg.svd(x.astype(np.float64), full_matrices=False)
        for r in (0, 1, 2, 4):
            residual = x-(u[:, :r]*s[:r])@vt[:r]
            np.testing.assert_allclose(np.sum(residual**2), np.sum(s[r:]**2), rtol=1e-12, atol=1e-20)
        x, _ = synthetic("tilecopy", 34, (32, 64))
        base = (x.reshape(-1, 256)[::2]+7.5).astype(np.int32)
        payload = frame(dict(codec="tilecopy", shape=list(x.shape)), [pack_indices(base, 4)])
        np.testing.assert_array_equal(decode(payload), x)
        pairs = x.reshape(-1, 512)[::-1].reshape(x.shape)
        np.testing.assert_array_equal(pairs.reshape(-1, 256)[::2], pairs.reshape(-1, 256)[1::2])

    def test_known_gaussian_covariance_and_waterfill(self):
        for rho in (0., .5, .9, .99):
            x, _ = synthetic(f"ar-{rho}", 32, (20000, 16))
            covariance = rho**np.abs(np.arange(16)[:, None]-np.arange(16))
            whitened = np.linalg.solve(np.linalg.cholesky(covariance), x.T).T
            np.testing.assert_allclose(np.cov(whitened, rowvar=False), np.eye(16), atol=.03)
            eigen = np.linalg.eigvalsh(covariance)
            distortions = [waterfill(eigen, rate) for rate in (0, .5, 1, 2, 3, 4)]
            self.assertTrue(np.all(np.diff(distortions) < 0))
            if rho == 0:
                self.assertAlmostEqual(distortions[3], .0625)
        x, info = synthetic("hetero", 33, (1000, 256))
        z = x/np.asarray(info["known_row_scales"])[:, None]
        self.assertLess(abs(float(np.var(z))-1), .015)
        y, _ = counterfactual(x, "within-row", 34)
        np.testing.assert_allclose(np.mean(y.astype(np.float64)**2, axis=1), np.mean(x.astype(np.float64)**2, axis=1))

    def test_tiny_open_and_circular_oracles(self):
        rng = np.random.default_rng(320010)
        mapping = rng.normal(size=16).astype(np.float32)
        target = rng.normal(size=8).astype(np.float16).astype(np.float32)
        # Enumerate open paths by initial 4-bit state and following seven bits.
        best = np.inf
        for start in range(16):
            for bits in itertools.product((0, 1), repeat=7):
                path = [start]
                for bit in bits:
                    path.append(((path[-1] << 1) & 15) | bit)
                best = min(best, float(np.sum((mapping[path]-target).astype(np.float64)**2)))
        path = viterbi(target, mapping, state_bits=4, stride=1)
        self.assertAlmostEqual(float(np.sum((mapping[path]-target).astype(np.float64)**2)), best, places=6)
        circular_best = np.inf
        for value in range(256):
            states = circular_states(bytes([value]), 8, 1, 4)
            circular_best = min(circular_best, float(np.sum((mapping[states]-target).astype(np.float64)**2)))
        output, paths = quantize(torch.from_numpy(target[None]), torch.from_numpy(mapping), state_bits=4, stride=1)
        achieved = float(np.sum((output.numpy()[0]-target).astype(np.float64)**2))
        self.assertGreaterEqual(achieved+1e-6, circular_best)
        packed = pack_path(paths.numpy()[0], state_bits=4, stride=1)
        np.testing.assert_array_equal(circular_states(packed, 8, 1, 4), paths.numpy()[0])
        self.toy_excess = achieved-circular_best
        # A frozen counterexample confirms that two-pass closure is a heuristic.
        rng = np.random.default_rng(320012)
        mapping = rng.normal(size=16).astype(np.float32)
        target = rng.normal(size=8).astype(np.float16).astype(np.float32)
        exact = min(float(np.sum((mapping[circular_states(bytes([v]), 8, 1, 4)].astype(np.float64)-target)**2))
                    for v in range(256))
        output, _ = cpu_circular(target, mapping, state_bits=4, stride=1)
        excess = float(np.sum((output.astype(np.float64)-target)**2))-exact
        self.assertAlmostEqual(excess, 1.9756831739975667, places=12)

    def test_clean_process_has_no_encoder_or_target(self):
        x = np.arange(1024, dtype=np.float32).reshape(32, 32)/100
        payload = codecs.scalar(x)
        with tempfile.TemporaryDirectory() as directory:
            stream = Path(directory)/"stream.bin"
            output = Path(directory)/"decoded.npy"
            stream.write_bytes(payload)
            code = ("import sys,numpy as np; from pathlib import Path; "
                    "from experiments.structure.decoder import decode; "
                    "assert 'experiments.structure.codecs' not in sys.modules; "
                    "assert 'experiments.manifests.weights' not in sys.modules; "
                    "np.save(sys.argv[2],decode(Path(sys.argv[1]).read_bytes()))")
            subprocess.run([__import__("sys").executable, "-c", code, str(stream), str(output)], check=True)
            np.testing.assert_array_equal(np.load(output), decode(payload))

    def test_output_metric_and_transpose_convention(self):
        rng = np.random.default_rng(320050)
        weights = rng.normal(size=(7, 11))
        error = rng.normal(size=weights.shape)*.1
        inputs = rng.normal(size=(101, 11))
        h = inputs.T@inputs/len(inputs)
        direct = np.sum((inputs@error.T)**2)/len(inputs)
        self.assertAlmostEqual(direct, np.trace(error@h@error.T), places=11)
        np.testing.assert_allclose(weights.T.T, weights)

    @unittest.skipUnless(torch.cuda.is_available(), "requires MI300X")
    def test_gpu_all_strides_payload_and_predictor(self):
        rng = np.random.default_rng(320060)
        x = rng.normal(size=(32, 256)).astype(np.float32)
        for stride in (1, 2, 3, 4):
            payload = codecs.trellis(x, stride=stride, multipliers=(1.,))
            meta, chunks, _ = unframe(payload)
            self.assertEqual(len(chunks[1]), x.size*stride//8)
            restored = decode(payload)
            values = state_map_reference = __import__("experiments.structure.decoder", fromlist=["state_map"]).state_map("1mad")
            scales = np.frombuffer(chunks[0], "<f2")
            normalized = x/scales[:, None].astype(np.float32)
            result, paths = quantize(torch.from_numpy(normalized).cuda(), torch.from_numpy(values).cuda(), stride=stride)
            np.testing.assert_array_equal(restored, (result.cpu().numpy()*scales[:, None]).astype(np.float16))
        for reset in (1, 4, 16, 64):
            payload = codecs.predictive(x, .5, reset=reset)
            meta, chunks, _ = unframe(payload)
            residual = decode(chunks[0]).astype(np.float32).reshape(-1, 256)
            expected = np.zeros_like(residual)
            for i in range(len(residual)):
                prior = expected[i-1] if i % reset else np.zeros(256)
                expected[i] = (.5*prior+residual[i]).astype(np.float16)
            np.testing.assert_array_equal(decode(payload), expected.reshape(x.shape))
        np.testing.assert_array_equal(codecs.lowrank(x, rank=0), codecs.trellis(x))
        payload = codecs.lowrank(x, rank=1)
        self.assertLessEqual(ledger(payload)["total_bpw"], 2.08)


if __name__ == "__main__":
    unittest.main()
