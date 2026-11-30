import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from experiments.reference.qtip.batched_trellis import quantize
from experiments.reference.qtip.codebooks import one_mad, three_inst
from experiments.reference.qtip.tailbite import quantize as cpu_quantize
from experiments.synthesis.computational import Op, Program, execute, prune, references
from experiments.synthesis.trellis_benchmark import planted
from experiments.synthesis.trellis_search import fit_proxy


class ComputationalSynthesisTest(unittest.TestCase):
    def test_all_state_reference_parity(self):
        states = np.arange(65536, dtype=np.uint32)
        refs = references()
        for name, func in (("qtip-1mad", one_mad), ("qtip-3inst", three_inst)):
            np.testing.assert_array_equal(execute(refs[name], states), func(states))

    def test_integer_overflow_and_masked_shift(self):
        p = Program((Op("MAD", ("s", 0xffffffff, 3)), Op("SHL", ("r0", 33)),
                     Op("UTOF", ("r1",)))).validate()
        states = np.array([0, 1, 2, 3, 0xffffffff], dtype=np.uint32)
        expected = np.array([(((int(s) * 0xffffffff + 3) & 0xffffffff) << 1) & 0xffffffff
                             for s in states], dtype=np.float32)
        np.testing.assert_array_equal(execute(p, states), expected)

    def test_half_sum_rounds_at_binary16(self):
        halves = np.array([[1, 2**-11], [1, 3*2**-11], [-2, 2**-10]], dtype=np.float16)
        bits = halves.view(np.uint16).astype(np.uint32)
        packed = bits[:, 0] | (bits[:, 1] << 16)
        p = Program((Op("BITCAST_F16X2", ("s",)), Op("HADD", ("r0",)))).validate()
        np.testing.assert_array_equal(execute(p, packed), (halves[:, 0]+halves[:, 1]).astype(np.float32))

    def test_types_reject_forward_or_wrong_type_references(self):
        for p in (Program((Op("UTOF", ("r0",)),)),
                  Program((Op("UTOF", ("s",)), Op("MUL", ("r0", 3))))):
            with self.assertRaises(ValueError):
                p.validate()

    def test_pruning_preserves_shared_dag(self):
        p = Program((Op("ADD", ("s", 3)), Op("MUL", ("s", 7)), Op("XOR", ("r1", "s")),
                     Op("UTOF", ("r2",)))).validate()
        q = prune(p)
        self.assertEqual(len(q.ops), 3)
        states = np.arange(65536, dtype=np.uint32)
        np.testing.assert_array_equal(execute(p, states), execute(q, states))

    def test_planted_programs_recovered_without_target_in_population(self):
        self.assertTrue(all(row["passed"] for row in planted().values()))

    def test_rowwise_encoder_matches_independent_cpu(self):
        rng = np.random.default_rng(271)
        targets = rng.normal(size=(4, 20)).astype(np.float32)
        maps = rng.normal(size=(4, 256)).astype(np.float32)
        decoded, paths = quantize(torch.from_numpy(targets), torch.from_numpy(maps), state_bits=8)
        for i in range(4):
            ref, path = cpu_quantize(targets[i], maps[i], state_bits=8)
            np.testing.assert_array_equal(paths[i].numpy(), path)
            np.testing.assert_array_equal(decoded[i].numpy(), ref)

    def test_proxy_near_constant_features_do_not_explode_on_raw_maps(self):
        rng = np.random.default_rng(291)
        features = np.abs(rng.normal(size=(128, 16)))
        features[:, 2] = rng.uniform(0, 1e-7, 128)
        errors = .07 + .05*features[:, 0]
        model = fit_proxy(features, errors)
        before = features[:1].copy()
        after = before.copy()
        after[:, 2] = 1.3
        self.assertGreaterEqual(float(model.std[2]), .05)
        self.assertLess(abs(float(model.predict(after)[0]-model.predict(before)[0])), .01)

    @unittest.skipUnless(torch.cuda.is_available(), "requires ROCm device")
    def test_compiled_grammar_all_states_and_dot_result_dependency(self):
        from experiments.hardware.computational_frontier import compile_module
        states = np.arange(65536, dtype=np.uint32)
        data = torch.from_numpy(states.astype(np.int32)).to("cuda")
        output = torch.empty(65536, device="cuda", dtype=torch.float32)
        programs = list(references().values())
        programs.append(Program((Op("MUL", ("s", 382949769)), Op("BYTESUM", ("r0",)),
                                 Op("F16LO", ("r1",)), Op("FMUL", ("r2", 65536.0)))).validate())
        with tempfile.TemporaryDirectory() as scratch:
            for program in programs:
                expected = execute(program, states)
                for optimized in (False, True):
                    module = compile_module(program, Path(scratch),
                        dot_bytes=optimized and any(op.code == "BYTESUM" for op in program.ops),
                        fast_div=optimized)
                    module.decode_kernel[(256,)](data, output, 65536, 256, enable_fp_fusion=False)
                    actual = output.cpu().numpy()
                    if optimized:
                        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
                    else:
                        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
