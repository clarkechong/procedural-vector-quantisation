"""Pinned upstream, all-state compiled maps and independent CPU packed-path audit."""

import argparse
import ast
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from experiments.hardware.computational_frontier import compile_module
from experiments.reference.qtip.batched_trellis import quantize
from experiments.reference.qtip.tailbite import pack_path, quantize as cpu_quantize
from experiments.structure.decoder import circular_states, state_map
from experiments.structure.study import dump, sha
from experiments.synthesis.computational import Op, Program, execute, references
from experiments.synthesis.trellis_benchmark import PIN


def run(out):
    torch.set_num_threads(2)
    upstream = Path("/tmp/qtip-official")
    commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if commit != PIN:
        raise ValueError("wrong QTIP checkout")
    source = upstream/"lib/codebook/bitshift.py"
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ("decode_1mad", "decode_3inst")]
    scope = dict(torch=torch, np=np)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), scope)
    states = np.arange(65536, dtype=np.uint32)
    upstream_checks = {}
    for name, decoder in (("1mad", "decode_1mad"), ("3inst-raw", "decode_3inst")):
        expected = scope[decoder](torch.from_numpy(states.astype(np.int64))).numpy()
        np.testing.assert_array_equal(expected, state_map(name))
        upstream_checks[name] = dict(exact_states=65536)
    specs = json.loads((out/"manifest.json").read_text())["frozen_maps"]
    programs = []
    for name, spec in specs.items():
        if isinstance(spec, dict):
            program = Program.from_dict(spec)
        else:
            program = references()["qtip-1mad" if spec == "1mad" else "qtip-3inst"]
            if spec == "3inst-normalized":
                raw = execute(program, states)
                rms = float(np.sqrt(np.mean(raw.astype(np.float64)**2)))
                program = Program((*program.ops, Op("FDIV", (f"r{len(program.ops)-1}", rms))), "3inst-normalized")
        programs.append((name, program))
    data = torch.from_numpy(states.astype(np.int32)).cuda()
    output = torch.empty(65536, device="cuda", dtype=torch.float32)
    compiled, paths = [], []
    target = np.random.default_rng(320099).normal(size=(2, 256)).astype(np.float32)
    for name, program in programs:
        expected = state_map(specs[name])
        for optimized in (False, True):
            module = compile_module(program, Path("runs/e32-structure-compressibility/generated"),
                dot_bytes=optimized and any(op.code == "BYTESUM" for op in program.ops), fast_div=optimized)
            module.decode_kernel[(256,)](data, output, 65536, 256, enable_fp_fusion=False)
            observed = output.cpu().numpy()
            if optimized:
                np.testing.assert_allclose(observed, expected, rtol=1e-6, atol=1e-6)
            else:
                np.testing.assert_array_equal(observed, expected)
            compiled.append(dict(map=name, optimized=optimized, states=65536,
                max_abs_difference=float(np.max(np.abs(observed-expected))),
                fp16_different_states=int(np.sum(observed.astype(np.float16) != expected.astype(np.float16))),
                strict_oracle="exact FP32; original-domain codec uses numerical map then scale then FP16",
                optimized_note="bounded rounding differences reported; not silently substituted into operational codec"))
        decoded, observed_path = quantize(torch.from_numpy(target).cuda(), torch.from_numpy(expected.copy()).cuda())
        for i in range(2):
            cpu, path = cpu_quantize(target[i], expected)
            np.testing.assert_array_equal(path, observed_path.cpu().numpy()[i])
            packed = pack_path(path)
            np.testing.assert_array_equal(circular_states(packed, 256, 2), path)
            np.testing.assert_array_equal(decoded.cpu().numpy()[i], expected[circular_states(packed, 256, 2)])
            paths.append(dict(map=name, vector=i, cpu_path_exact=True, independent_packed_exact=True, payload_bytes=len(packed)))
    dump(out/"fixtures/reference-audit.json", dict(status="PASS", pinned_commit=PIN, upstream_source_sha256=sha(source),
        all_state_upstream=upstream_checks, compiled=compiled, path_checks=paths,
        source_target_seed=320099, normalized_raw_separated=True))
    print("PASS upstream parity,12 compiled all-state checks,12 CPU/packed path checks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
