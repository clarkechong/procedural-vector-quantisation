"""Exact torch/CPU parity and bounded throughput for fused offline DP steps."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.reference.qtip.batched_trellis import quantize as torch_quantize
from experiments.reference.qtip.tailbite import quantize as cpu_quantize
from experiments.structure.fast_trellis import quantize
from experiments.structure.decoder import state_map
from experiments.structure.study import dump, sha


def run(out):
    torch.set_num_threads(2)
    specs = json.loads((out/"manifest.json").read_text())["frozen_maps"]
    rng = np.random.default_rng(320087)
    data = torch.from_numpy(rng.normal(size=(17, 256)).astype(np.float32)).cuda()
    cases = []
    for name, spec in specs.items():
        values = state_map(spec)
        mapping = torch.from_numpy(values.copy()).cuda()
        for stride in (1, 2, 3, 4):
            expected, path = torch_quantize(data, mapping, stride=stride)
            observed, actual_path = quantize(data, mapping, stride=stride)
            torch.testing.assert_close(actual_path, path, rtol=0, atol=0)
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            # CPU oracle for one complete path per frozen map/stride.
            cpu, cpu_path = cpu_quantize(data[0].cpu().numpy(), values, stride=stride)
            np.testing.assert_array_equal(cpu_path, actual_path[0].cpu().numpy())
            cases.append(dict(map=name, stride=stride, vectors=17, exact_gpu_paths=17, cpu_exact_paths=1))
        print(f"exact fast encoder parity: {name}, all four strides", flush=True)
    mapping = torch.from_numpy(state_map("1mad").copy()).cuda()
    data = torch.from_numpy(rng.normal(size=(4096, 256)).astype(np.float32)).cuda()
    reference = []
    for i in range(0, len(data), 128):
        reference.append(torch_quantize(data[i:i+128], mapping)[1].cpu())
    reference = torch.cat(reference)
    timings = []
    for batch in (128, 512, 2048):
        quantize(data[:batch], mapping)
        torch.cuda.synchronize()
        seconds = []
        for repeat in range(2):
            start = time.perf_counter()
            paths = []
            for i in range(0, len(data), batch):
                paths.append(quantize(data[i:i+batch], mapping)[1])
            torch.cuda.synchronize()
            seconds.append(time.perf_counter()-start)
            torch.testing.assert_close(torch.cat(paths).cpu(), reference, rtol=0, atol=0)
        timings.append(dict(batch=batch, seconds=seconds, tiles_per_second=4096/float(np.median(seconds)), exact_paths=4096))
        print(timings[-1], flush=True)
    dump(out/"fast-encoder-audit.json", dict(status="PASS", cases=cases, timings=timings,
         implementation="same two-pass midpoint trellis; fused state transition/error updates; FP16 targets, FP32 cost; FMA disabled",
         source_sha256=sha("experiments/structure/fast_trellis.py"), seeds=[320087],
         cpu_path_checks=len(cases), gpu_small_path_checks=sum(r["vectors"] for r in cases),
         claim="offline encoder acceleration only; no inference or GPU-saturation claim"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
