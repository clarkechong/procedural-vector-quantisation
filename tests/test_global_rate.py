"""Independent mathematical and malformed-stream contracts for E32G/H."""

import itertools
import unittest

import numpy as np

from experiments.global_rate.codecs import Bank, encode_factors, hybrid, scalar_stream
from experiments.global_rate.decoder import decode, factors, factor_product,byte_ledger
from experiments.structure.decoder import frame, unframe,pack_indices


class GlobalRateTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(323001)

    def test_svd_tail_and_quantization_bound(self):
        x = self.rng.normal(size=(19, 13))
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        for rank in (0, 1, 4, 12):
            continuous = (u[:, :rank]*s[:rank])@vt[:rank]
            tail = np.sum(s[rank:]**2)
            self.assertAlmostEqual(float(np.sum((x-continuous)**2)), float(tail), places=10)
            for precision in ("fp16", "int8", "int4"):
                if rank == 0 and precision != "fp16":
                    continue
                stream = encode_factors(u, s, vt, rank, precision)
                self.assertGreaterEqual(float(np.sum((x-factor_product(stream))**2))+1e-8, tail)

    def test_rank_zero_and_zero_residual(self):
        x = self.rng.normal(size=(16, 256)).astype(np.float32)
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        residual, _ = scalar_stream(x, 2, multipliers=(.9, 1., 1.1))
        zero = encode_factors(u, s, vt, 0, "fp16")
        np.testing.assert_array_equal(decode(hybrid(zero, residual)), decode(residual))
        signed=np.full_like(x,-0.,dtype=np.float16)
        identity=frame(dict(codec="identity",shape=list(x.shape),dtype="<f2"),[signed.tobytes()])
        self.assertEqual(decode(hybrid(zero,identity)).tobytes(),signed.tobytes())
        full = encode_factors(u, s, vt, 4, "int4")
        empty = frame(dict(codec="zero", shape=list(x.shape)), [])
        np.testing.assert_array_equal(decode(hybrid(full, empty)), factor_product(full).astype(np.float16))

    def test_direct_two_term(self):
        x = self.rng.normal(size=(16, 256)).astype(np.float32)
        u, s, vt = np.linalg.svd(x, full_matrices=False)
        factor = encode_factors(u, s, vt, 4, "int8")
        residual, _ = scalar_stream(x-factor_product(factor), 2, multipliers=(1.,))
        a, b = factors(factor)
        # Independent contraction, not the decoder's matrix multiplication.
        exact = np.einsum("ir,rj->ij", a.astype(np.float64), b.astype(np.float64)).astype(np.float32)
        expected = (exact+decode(residual).astype(np.float32)).astype(np.float16)
        stream=hybrid(factor,residual)
        np.testing.assert_array_equal(decode(stream), expected)
        self.assertEqual(sum(byte_ledger(stream)["bytes_by_field"].values()),len(stream))
        inp = self.rng.normal(size=(3, 256))
        out = (inp@b.astype(np.float64).T)@a.astype(np.float64).T + inp@decode(residual).astype(np.float64).T
        materialized = inp@(a.astype(np.float64)@b.astype(np.float64)+decode(residual)).T
        np.testing.assert_allclose(out, materialized, rtol=1e-11, atol=1e-11)

    def test_mixed_assignment_exhaustive(self):
        x = self.rng.normal(size=(3, 256)).astype(np.float32)
        bank = Bank(x, "scalar", multipliers=(1.,))
        for bits in (0, 1, 2, 3, 4):
            bank.ensure(bits)
        # Enumerate all legal assignments of all adjacent mode pairs; compare
        # complete serialized bytes, including changing JSON length fields.
        for budget in (240, 280, 330, 390, 440, 520):
            payload, _ = bank.mixed(budget)
            self.assertLessEqual(len(payload), budget)
            got = float(np.sum((decode(payload).astype(np.float64)-x)**2))
            meta, chunks, _ = unframe(payload)
            if meta["codec"] != "mixed-tiles":
                continue
            candidates = []
            for low in range(4):
                for assignment in itertools.product((low, low+1), repeat=3):
                    modes = np.array(assignment, dtype=np.uint8)
                    levels = {str(b): np.frombuffer(unframe(bank.items[b]["payload"])[1][0], "<f2").tolist()
                              for b in (low, low+1) if b}
                    trialmeta = dict(codec="mixed-tiles", shape=list(x.shape), kind="scalar", map=None, levels=levels)
                    scales = np.array([bank.items[b]["scales"][j] for j, b in enumerate(assignment)], dtype="<f2")
                    raw = b"".join(bank.items[b]["raw"][modes == b].tobytes() for b in (low, low+1))
                    trial = frame(trialmeta, [scales.tobytes(), modes.tobytes(), raw])
                    if len(trial) <= budget:
                        candidates.append(float(np.sum((decode(trial).astype(np.float64)-x)**2)))
            if candidates:
                self.assertAlmostEqual(got, min(candidates), places=10)

    def test_malformed_and_deterministic(self):
        x = self.rng.normal(size=(5, 256)).astype(np.float32)
        b = Bank(x, "scalar", multipliers=(1.,))
        stream, _ = b.mixed(600)
        self.assertEqual(stream, b.mixed(600)[0])
        for bad in (stream[:-1], stream+b"x", b"bad"):
            with self.assertRaises((ValueError, KeyError)):
                decode(bad)
        meta, chunks, _ = unframe(stream)
        if meta["codec"] == "mixed-tiles":
            broken = chunks.copy()
            broken[1] = bytes([9])*len(broken[1])
            with self.assertRaises(ValueError):
                decode(frame(meta, broken))

    def test_uniform_mode_omits_unnecessary_mask(self):
        x=self.rng.normal(size=(32,256)).astype(np.float32)
        bank=Bank(x,"scalar",multipliers=(1.,))
        bank.ensure(2)
        fixed=bank.items[2]["payload"]
        selected,info=bank.mixed(len(fixed))
        self.assertEqual(selected,fixed)
        self.assertEqual(info["assignment"],"fixed-rate stream; no unnecessary mode mask")

    def test_mixed_vq_independent_bytes(self):
        for low,high in ((0,1),(2,3)):
            tables=[(np.arange((1<<b)*4,dtype=np.float32).reshape(1<<b,4)/16).astype(np.float16) for b in (low,high)]
            ids=[np.arange(64,dtype=np.int32)%(1<<b) for b in (low,high)]
            raw=frame(dict(codec="mixed-vq-tiles",shape=[2,256],d=4,low_bits=low,high_bits=high),
                [tables[0].astype("<f2").tobytes(),tables[1].astype("<f2").tobytes(),bytes([low,high]),
                 pack_indices(ids[0],low)+pack_indices(ids[1],high)])
            expected=np.stack([t[i].ravel() for t,i in zip(tables,ids)])
            np.testing.assert_array_equal(decode(raw),expected)
            with self.assertRaises(ValueError):decode(raw[:-1])
            meta,chunks,_=unframe(raw)
            chunks[2]=bytes([high+1,low])
            with self.assertRaises(ValueError):decode(frame(meta,chunks))

    def test_mixed_vq_encoding_budget_and_determinism(self):
        from experiments.global_rate.vq_rate import encode
        x=self.rng.normal(size=(16,256)).astype(np.float32)
        raw,info=encode(x,500)
        self.assertLessEqual(len(raw),500)
        self.assertEqual(decode(raw).shape,x.shape)
        self.assertTrue(np.isfinite(decode(raw)).all())
        self.assertEqual(raw,encode(x,500)[0])

    def test_mixed_vq_tiny_exact_assignment(self):
        from experiments.global_rate.vq_rate import allocate_pair
        x=self.rng.normal(size=(3,256)).astype(np.float32)
        tables=[self.rng.normal(size=(k,4)).astype(np.float16) for k in (2,4)]
        items=[]
        for table in tables:
            vectors=x.reshape(-1,4).astype(np.float64)
            distance=np.sum((vectors[:,None]-table.astype(np.float64)[None])**2,axis=2)
            ids=distance.argmin(1).reshape(3,64)
            y=table[ids].reshape(3,256)
            items.append(dict(ids=ids,error=np.sum((y.astype(np.float64)-x)**2,axis=1)))
        def assemble(modes):
            raw=b"".join(pack_indices(items[i]["ids"][modes==b],b) for i,b in enumerate((1,2)))
            return frame(dict(codec="mixed-vq-tiles",shape=[3,256],d=4,low_bits=1,high_bits=2),
                [tables[0].astype("<f2").tobytes(),tables[1].astype("<f2").tobytes(),np.asarray(modes,np.uint8).tobytes(),raw])
        minimum=len(assemble(np.ones(3,np.uint8)))
        for budget in range(minimum,minimum+30):
            raw,modes,_=allocate_pair(1,2,items[0]["error"],items[1]["error"],budget,assemble)
            candidates=[]
            for a in itertools.product((1,2),repeat=3):
                trial=assemble(np.array(a,np.uint8))
                if len(trial)<=budget:
                    candidates.append(float(np.sum((decode(trial).astype(np.float64)-x)**2)))
            self.assertLessEqual(len(raw),budget)
            self.assertAlmostEqual(float(np.sum((decode(raw).astype(np.float64)-x)**2)),min(candidates),places=10)

    def test_zero_energy_signed_zero_and_odd_padding(self):
        for x in (np.zeros((3, 257), np.float32), np.full((3, 257), -0., np.float32)):
            stream, _ = Bank(x, "scalar", multipliers=(1.,)).mixed(300)
            y = decode(stream)
            self.assertEqual(y.shape, x.shape)
            self.assertTrue(np.all(y == 0))
            self.assertEqual(unframe(stream)[0]["codec"],"zero")
        overflow=frame(dict(codec="scalar",shape=[1,256],bits=1,group=256,geometry="native"),
            [np.array([-2.,2.],dtype="<f2").tobytes(),np.array([65504],dtype="<f2").tobytes(),bytes(32)])
        with np.errstate(over="ignore"),self.assertRaises(ValueError):decode(overflow)


if __name__ == "__main__":
    unittest.main()
