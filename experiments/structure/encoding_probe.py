"""Bounded encoder batch-size probe; no decoder/inference speed claim."""

import argparse
from pathlib import Path
import time

import numpy as np
import torch

from experiments.reference.qtip.batched_trellis import quantize
from experiments.structure.decoder import state_map
from experiments.structure.study import dump


def run(out):
    torch.set_num_threads(2)
    target = torch.from_numpy(np.random.default_rng(320088).normal(size=(4096, 256)).astype(np.float32)).cuda()
    mapping = torch.from_numpy(state_map("1mad").copy()).cuda()
    quantize(target[:128], mapping)
    torch.cuda.synchronize()
    rows, reference = [], None
    for batch in (128, 512, 2048, 4096):
        times = []
        for repeat in range(2):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            paths = []
            for i in range(0, len(target), batch):
                _, path = quantize(target[i:i+batch], mapping)
                paths.append(path)
            torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
            observed = torch.cat(paths).cpu().numpy()
            if reference is None:
                reference = observed
            else:
                np.testing.assert_array_equal(reference, observed)
        rows.append(dict(batch=batch, times_seconds=times, median_tiles_per_second=4096/float(np.median(times)),
                         peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(), exact_path_parity=True))
        print(rows[-1], flush=True)
    dump(out/"encoder-throughput-probe.json", dict(status="PASS", rows=rows, target_seed=320088, vectors=4096,
         implementation="unchanged validated torch two-pass QTIP encoder", claim="offline encoding throughput only; does not measure GPU saturation or inference"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
