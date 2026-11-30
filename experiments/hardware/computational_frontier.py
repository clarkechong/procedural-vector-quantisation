"""Compile typed maps for gfx942 and measure decode and fused GEMM cost.

Generated Python stays in ignored runs/. Preserved assembly, register metadata,
all-state CPU/GPU parity, dependent-chain time, and event timings are evidence;
grammar lengths are never substituted for compiled instruction counts.
"""

import argparse
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
import triton
import triton.testing

from experiments.reference.qtip.tailbite import unpack_path, pack_path
from experiments.synthesis.computational import Program, SIGNATURES, execute
from experiments.synthesis.trellis_benchmark import evaluate, manifest, sha, summarize, write_csv, write_json


def lower(program, dot_bytes=False, fast_div=False):
    lines = []
    for i, op in enumerate(program.ops):
        types, result = SIGNATURES[op.code]
        args = [a if isinstance(a, str) else
                f"tl.full((), {int(a)}, tl.uint32)" if t == "u32" else
                f"tl.full((), {float(np.float32(a))!r}, tl.float32)"
                for a, t in zip(op.args, types)]
        x = args[0]
        b = args[1] if len(args) > 1 else None
        match op.code:
            case "ADD" | "SUB" | "MUL" | "AND" | "OR" | "XOR":
                symbol = dict(ADD="+", SUB="-", MUL="*", AND="&", OR="|", XOR="^")[op.code]
                expr = f"({x} {symbol} {b})"
            case "MAD": expr = f"({x} * {b} + {args[2]})"
            case "NOT": expr = f"(~{x})"
            case "SHL": expr = f"({x} << ({b} & 31))"
            case "SHR": expr = f"({x} >> ({b} & 31))"
            case "ROTL": expr = f"(({x} << ({b} & 31)) | ({x} >> ((32 - {b}) & 31)))"
            case "BFE": expr = f"(({x} >> ({b} & 31)) & ((1 << ({args[2]} & 31)) - 1))"
            case "POPCOUNT":
                expr = ('tl.inline_asm_elementwise("v_bcnt_u32_b32 $0, $1, 0;", '
                        f'constraints="=v,v", args=[{x}], dtype=tl.uint32, is_pure=True, pack=1)')
            case "BYTESUM":
                if dot_bytes:
                    # The immediate dot4 -> cvt consumer failed all-state parity
                    # on this stack. Keep explicit dependency separation and
                    # account for it in assembly and latency measurements.
                    expr = ('tl.inline_asm_elementwise("v_dot4_u32_u8 $0, $1, $2, 0;\\ns_nop 3;", '
                            f'constraints="=&v,v,v", args=[{x}, tl.full({x}.shape, 0x01010101, tl.uint32)], '
                            'dtype=tl.uint32, is_pure=True, pack=1)')
                else:
                    expr = "(" + " + ".join(f"(({x} >> {shift}) & 255)" for shift in (0, 8, 16, 24)) + ")"
            case "HALFSUM": expr = f"(({x} & 65535) + ({x} >> 16))"
            case "UTOF": expr = f"{x}.to(tl.float32)"
            case "ITOF": expr = f"{x}.to(tl.int32).to(tl.float32)"
            case "I8TOF": expr = f"{x}.to(tl.int8).to(tl.float32)"
            case "BITCAST_F16X2": expr = x
            case "F16LO": expr = f"{x}.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)"
            case "F16HI": expr = f"({x} >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)"
            case "HADD":
                expr = (f"({x}.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) + "
                        f"({x} >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32))"
                        ".to(tl.float16).to(tl.float32)")
            case "FADD": expr = f"({x} + {b})"
            case "FSUB": expr = f"({x} - {b})"
            case "FMUL": expr = f"({x} * {b})"
            case "FDIV":
                if fast_div and not isinstance(op.args[1], str):
                    reciprocal = float(np.float32(1 / np.float32(op.args[1])))
                    expr = f"({x} * tl.full((), {reciprocal!r}, tl.float32))"
                else:
                    expr = f"tl.div_rn({x}, {b})"
        if result == "u32":
            expr = f"{expr}.to(tl.uint32)"
        lines.append(f"    r{i} = {expr}")
    return "\n".join(lines) + f"\n    return r{len(program.ops)-1}\n"


KERNELS = '''
@triton.jit
def decode_kernel(states, output, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    s = tl.load(states + i, i < N, 0).to(tl.uint32)
    value = numerical(s)
    tl.store(output + i, value, i < N)


@triton.jit
def chain_kernel(states, output, STEPS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    s = tl.load(states + i).to(tl.uint32)
    for j in range(STEPS):
        value = numerical(s)
        s = value.to(tl.uint32, bitcast=True) & 65535
    tl.store(output + i, s)


@triton.jit
def fused_kernel(payload, activation, output, M: tl.constexpr, N: tl.constexpr,
                 K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + ks
        tile = k // 256
        byte = (k % 256) // 4
        base = rows[:, None] * (K // 4) + tile[None, :] * 64
        valid = (rows[:, None] < M) & (k[None, :] < K)
        b0 = tl.load(payload + base + byte[None, :], valid, 0).to(tl.uint32)
        b1 = tl.load(payload + base + ((byte[None, :] + 1) % 64), valid, 0).to(tl.uint32)
        b2 = tl.load(payload + base + ((byte[None, :] + 2) % 64), valid, 0).to(tl.uint32)
        s = (((b0 << 16) | (b1 << 8) | b2) >> (8 - 2 * (k[None, :] % 4))) & 65535
        weight = numerical(s).to(tl.float16)
        x = tl.load(activation + k[:, None] * N + cols[None, :],
                    (k[:, None] < K) & (cols[None, :] < N), 0)
        acc += tl.dot(weight, x)
    tl.store(output + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))
'''


def compile_module(program, scratch, dot_bytes=False, fast_div=False):
    scratch.mkdir(parents=True, exist_ok=True)
    code = "import triton\nimport triton.language as tl\n\n@triton.jit\ndef numerical(s):\n"
    code += lower(program, dot_bytes=dot_bytes, fast_div=fast_div) + KERNELS
    name = f"computed_{program.key}_{int(dot_bytes)}_{int(fast_div)}"
    path = scratch / (name + ".py")
    path.write_text(code)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def assembly_stats(kernel, path):
    assembly = kernel.asm["amdgcn"]
    path.write_text(assembly)
    counts = Counter()
    for line in assembly.splitlines():
        match = re.match(r"\s*((?:v|s|global|flat|buffer|ds|scratch)_[a-zA-Z0-9_]+)\s", line)
        if match:
            counts[match[1]] += 1
    metadata = kernel.metadata._asdict()
    return dict(instruction_mnemonics=dict(counts), static_instruction_count=sum(counts.values()),
                vector_instruction_count=sum(n for k, n in counts.items() if k.startswith("v_")),
                vgpr=kernel.n_regs, spills=kernel.n_spills,
                shared_bytes=metadata.get("shared"), metadata=metadata,
                note="static kernel assembly, includes addressing and loop/control; not dynamic instructions per weight")


def timing(fn, rep=100):
    median, q20, q80 = triton.testing.do_bench(fn, warmup=25, rep=rep, quantiles=[.5, .2, .8])
    return dict(median_ms=median, q20_ms=q20, q80_ms=q80)


def packed_states(payload, length):
    # Independent CPU unpacker, without requiring the random payload to be an
    # encoded optimum. Every arbitrary circular bitstream defines a valid path.
    i = np.arange(length)
    base = (i // 256) * 64
    byte = (i % 256) // 4
    bits = payload[:, base + byte].astype(np.uint32) << 16
    bits |= payload[:, base + ((byte + 1) % 64)].astype(np.uint32) << 8
    bits |= payload[:, base + ((byte + 2) % 64)].astype(np.uint32)
    states = ((bits >> (8 - 2 * (i % 4))) & 65535).astype(np.uint16)
    for row in range(min(16, len(payload))):
        for tile in (0, length // 256 - 1):
            ref = unpack_path(payload[row, tile*64:(tile+1)*64].tobytes(), 256)
            np.testing.assert_array_equal(states[row, tile*256:(tile+1)*256], ref)
    return states


def export_payloads(run, results):
    """Exercise actual serialized 512-bit candidate payloads and table-free decode."""
    out = run / "confirmation"
    targets = np.load(out / "errors.npz")["targets"][:8]
    programs = [Program.from_dict(r["program"]) for r in results]
    maps = np.stack([execute(p, np.arange(65536, dtype=np.uint32)) for p in programs])
    errors, elapsed, paths = evaluate(maps, targets, paths=True)
    observations = []
    for j, (r, p) in enumerate(zip(results, programs)):
        payload = bytearray()
        for i in range(len(targets)):
            path = paths[j*len(targets)+i]
            packed = pack_path(path)
            recovered = unpack_path(packed, 256)
            np.testing.assert_array_equal(path, recovered)
            direct = execute(p, recovered)
            np.testing.assert_array_equal(direct, maps[j, path])
            error = float(np.mean((direct.astype(np.float64)-targets[i])**2))
            if abs(error-errors[j, i]) > 1e-8:
                raise AssertionError("packed computational decoder changed MSE")
            payload.extend(packed)
        path = out / (r["name"]+".bin")
        path.write_bytes(payload)
        active = [bit for bit in range(16) if np.any(maps[j] != maps[j, np.arange(65536) ^ (1<<bit)])]
        observations.append(dict(name=r["name"], vectors=len(targets), bytes=len(payload),
            bytes_per_vector=len(payload)/len(targets), sha256=sha(path),
            unique_outputs=len(np.unique(maps[j])), active_state_bits=active,
            full_map_sha256=hashlib.sha256(maps[j].tobytes()).hexdigest(),
            all_state_mean=float(maps[j].mean(dtype=np.float64)),
            all_state_rms=float(np.sqrt(np.mean(maps[j].astype(np.float64)**2)))))
    write_json(out / "payload-roundtrip.json", dict(passed=True, elapsed_s=elapsed,
        decoder="unpack_path followed by numerical IR execution, no output lookup table",
        results=observations))
    print("all candidate payloads round-trip at exactly 512 bits/vector", flush=True)


def run(args):
    confirmation = json.loads((args.run / "confirmation/summary.json").read_text())
    if not confirmation["hardware_gate"]:
        raise RuntimeError("competitive holdout gate not passed")
    out = args.run / "hardware"
    out.mkdir(parents=True, exist_ok=True)
    manifest(out, args, "running")
    results = confirmation["results"]
    export_payloads(args.run, results)
    # Compile every preselected finalist, including slower good-quality DAGs;
    # measured hardware cost determines their joint distortion/cost frontier.
    chosen = [r for r in results if r["name"].startswith("28") or
              r["name"] in ("qtip-1mad", "qtip-3inst-normalized")]
    rng = np.random.default_rng(300030)
    count = args.decode_states
    states = torch.from_numpy((np.arange(count, dtype=np.uint32) & 65535).astype(np.uint16)).to("cuda")
    decoded = torch.empty(count, device="cuda", dtype=torch.float32)
    chain_out = torch.empty(256, device="cuda", dtype=torch.uint32)
    packed_np = rng.integers(0, 256, (args.rows, args.length//4), dtype=np.uint8)
    payload = torch.from_numpy(packed_np).to("cuda")
    state_np = packed_states(packed_np, args.length)
    activations = {b: torch.from_numpy(rng.standard_normal((args.length, b)).astype(np.float16)).to("cuda")
                   for b in args.batches}
    observations, quality = [], []
    hardware_maps, hardware_tags = [], []
    for reference in chosen:
        name = reference["name"]
        program = Program.from_dict(reference["program"])
        variant_summaries = []
        has_bytes = any(op.code == "BYTESUM" for op in program.ops)
        variants = (False, True) if has_bytes or any(op.code == "FDIV" for op in program.ops) else (False,)
        for optimized in variants:
            dot_bytes = optimized and has_bytes
            variant = "optimized" if optimized else "strict"
            tag = f"{name}-{variant}"
            module = compile_module(program, args.scratch, dot_bytes, fast_div=optimized)
            kernel = module.decode_kernel[(triton.cdiv(count, 256),)](states, decoded, count, 256,
                                                                      enable_fp_fusion=False)
            expected = execute(program, np.arange(65536, dtype=np.uint32))
            observed = decoded[:65536].cpu().numpy()
            if not optimized:
                np.testing.assert_array_equal(observed, expected)
            else:
                np.testing.assert_allclose(observed, expected, atol=1e-6, rtol=1e-6)
            metadata = assembly_stats(kernel, out / (tag + "-decode.amdgcn"))
            measure = timing(lambda: module.decode_kernel[(triton.cdiv(count, 256),)](
                states, decoded, count, 256, enable_fp_fusion=False), args.rep)
            chain_times = {}
            for steps in (0, 256, 1024):
                launch = lambda: module.chain_kernel[(1,)](states, chain_out, steps, 256,
                                                             enable_fp_fusion=False)
                ck = launch()
                chain_times[steps] = timing(launch, args.rep)["median_ms"]
                if steps == 1024:
                    assembly_stats(ck, out / (tag + "-chain.amdgcn"))
            latency_ns = (chain_times[1024] - chain_times[256]) * 1e6 / 768
            write_json(out / (tag + "-decode.json"), dict(name=name, variant=variant,
                all_state_checked=65536, exact_fp32_states=int(np.sum(observed == expected)),
                exact_fp16_states=int(np.sum(observed.astype(np.float16) == expected.astype(np.float16))),
                max_abs_output_difference=float(np.max(np.abs(observed-expected))),
                logical_ops=len(program.ops), program=program.to_dict(),
                **metadata, **measure, states=count,
                decoded_weights_per_second=count / measure["median_ms"] * 1000,
                chain_median_ms=chain_times, dependent_step_ns=latency_ns,
                chain_note="single workgroup, state <- bitcast(map(state)) & 65535; effective program dependency latency"))
            dense_np = observed[state_np].astype(np.float16)
            hardware_maps.append(observed.astype(np.float16).astype(np.float32))
            hardware_tags.append((name, variant))
            dense = torch.from_numpy(dense_np).to("cuda")
            for batch in args.batches:
                x = activations[batch]
                output = torch.empty((args.rows, batch), device="cuda", dtype=torch.float32)
                best = None
                trials = []
                # Same tuning grid and numerical lowering for every map/reference.
                for bm, bn, bk, warps in ((16, 16, 64, 4), (32, 16, 64, 4),
                                          (32, 32, 64, 4), (32, 32, 128, 4)):
                    grid = (triton.cdiv(args.rows, bm), triton.cdiv(batch, bn))
                    launch = lambda: module.fused_kernel[grid](payload, x, output, args.rows,
                        batch, args.length, bm, bn, bk, num_warps=warps, enable_fp_fusion=False)
                    compiled = launch()
                    actual = output[:32].cpu().numpy()
                    expected_dot = (dense[:32].float() @ x.float()).cpu().numpy()
                    max_error = float(np.max(np.abs(actual - expected_dot)))
                    np.testing.assert_allclose(actual, expected_dot, atol=.025, rtol=.003)
                    t = timing(launch, args.rep)
                    trial = dict(bm=bm, bn=bn, bk=bk, warps=warps, **t, max_abs_error=max_error)
                    trials.append(trial)
                    if best is None or t["median_ms"] < best["median_ms"]:
                        best = trial
                        meta = assembly_stats(compiled, out / (tag + f"-batch{batch}-fused.amdgcn"))
                dense_measure = timing(lambda: torch.mm(dense, x), args.rep)
                row = dict(name=name, variant=variant, batch=batch, mse=reference["mse"],
                           grammar_ops=len(program.ops), **best, vgpr=meta["vgpr"], spills=meta["spills"],
                           static_instructions=meta["static_instruction_count"],
                           weights_per_second=args.rows*args.length*1000/best["median_ms"],
                           effective_payload_gb_s=packed_np.size / best["median_ms"] / 1e6,
                           dense_fp16_ms=dense_measure["median_ms"],
                           dense_over_fused=dense_measure["median_ms"]/best["median_ms"])
                observations.append(row)
                variant_summaries.append(row)
                write_json(out / (tag + f"-batch{batch}-tuning.json"), dict(trials=trials, best=best,
                    compiled=meta, dense_timing=dense_measure))
                write_csv(out / "measurements.csv", observations)
                print(tag, "batch", batch, "ms", best["median_ms"], "vgpr", meta["vgpr"], flush=True)
        quality.append(dict(name=name, mse=reference["mse"], variants=variant_summaries))
    # FP16 weight conversion and reciprocal division can shift rounding. Check
    # distortion with the actual compiled map, at the same rate and boundary.
    targets = np.load(args.run / "confirmation/errors.npz")["targets"]
    hardware_errors, quality_seconds, _ = evaluate(np.stack(hardware_maps), targets)
    hardware_mse = {tag:float(error.mean()) for tag, error in zip(hardware_tags, hardware_errors)}
    write_json(out / "compiled-quality.json", dict(elapsed_s=quality_seconds,
        results=[dict(name=tag[0], variant=tag[1], **summarize(error))
                 for tag, error in zip(hardware_tags, hardware_errors)]))
    np.savez_compressed(out / "compiled-quality-errors.npz", errors=hardware_errors)
    for row in observations:
        row["ir_mse"] = row["mse"]
        row["mse"] = hardware_mse[(row["name"], row["variant"])]
    write_csv(out / "measurements.csv", observations)
    write_json(out / "summary.json", dict(results=quality, rows=args.rows, length=args.length,
        batches=args.batches, payload_bpw=2, payload_bytes=int(packed_np.size),
        dtype="FP16 map outputs and activations, FP32 MFMA accumulation",
        timing="Triton event benchmark with cache flush; median and 20/80 quantiles",
        scope="synthetic fused decode-and-matrix multiply microbenchmark; no model end-to-end claim",
        instruction_scope="static generated kernel assembly counts; dependency chain measures full program, not individual ISA latency"))
    manifest(out, args, "complete")


def quality_only(args):
    """Complete a hardware run's quality check without repeating its timings."""
    out = args.run / "hardware"
    observations = list(csv.DictReader((out / "measurements.csv").open()))
    tags = list(dict.fromkeys((r["name"], r["variant"]) for r in observations))
    states = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16)
    output = torch.empty(65536, device="cuda", dtype=torch.float32)
    maps = []
    for name, variant in tags:
        record = json.loads((out / f"{name}-{variant}-decode.json").read_text())
        program = Program.from_dict(record["program"])
        module = compile_module(program, args.scratch,
            dot_bytes=variant == "optimized" and any(op.code == "BYTESUM" for op in program.ops),
            fast_div=variant == "optimized")
        module.decode_kernel[(256,)](states, output, 65536, 256, enable_fp_fusion=False)
        maps.append(output.half().float().cpu().numpy())
    targets = np.load(args.run / "confirmation/errors.npz")["targets"]
    errors, elapsed, _ = evaluate(np.stack(maps), targets)
    measured = {tag:summarize(e) for tag,e in zip(tags, errors)}
    write_json(out / "compiled-quality.json", dict(elapsed_s=elapsed,
        results=[dict(name=tag[0], variant=tag[1], **measured[tag]) for tag in tags]))
    np.savez_compressed(out / "compiled-quality-errors.npz", errors=errors)
    for row in observations:
        row["ir_mse"] = float(row.get("ir_mse", row["mse"]))
        row["mse"] = measured[(row["name"],row["variant"])]["mse"]
    write_csv(out / "measurements.csv", observations)
    summary = json.loads((out / "summary.json").read_text())
    for group in summary["results"]:
        for row in group["variants"]:
            row["ir_mse"] = row.get("ir_mse", row["mse"])
            row["mse"] = measured[(row["name"], row["variant"])]["mse"]
    summary["compiled_quality_checked"] = True
    write_json(out / "summary.json", summary)
    manifest(out, args, "complete")
    print("actual compiled FP16 map distortion checked for", len(tags), "variants", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, default=Path("runs/e27-30-synthesis/generated"))
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 16, 64])
    parser.add_argument("--decode-states", type=int, default=8*1024*1024)
    parser.add_argument("--rep", type=int, default=100)
    parser.add_argument("--quality-only", action="store_true")
    args = parser.parse_args()
    if args.length % 256:
        parser.error("length must be divisible by 256")
    quality_only(args) if args.quality_only else run(args)


if __name__ == "__main__":
    main()
