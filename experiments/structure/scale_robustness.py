"""Post-freeze development-only scale sensitivity; never retunes confirmation."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.manifests.weights import Weights
from experiments.structure import codecs
from experiments.structure.decoder import decode, transform, unframe
from experiments.structure.storage import read_stream
from experiments.structure.study import dump, record


MULTIPLIERS = (.5, .625, .75, .875, .9, .95, 1., 1.05, 1.1, 1.125, 1.25, 1.5, 1.75, 2., 2.5, 3., 4.)


def scale_choices(out, x, rows):
    result = []
    for row in rows:
        target = transform(x, row["metadata"]["geometry"]).reshape(-1, 256)
        base = np.maximum(np.sqrt(np.mean(target.astype(np.float64)**2, axis=1)).astype(np.float32), 2**-24)
        _, chunks, _ = unframe(read_stream(out/row["stream"]))
        ratio = np.frombuffer(chunks[0], "<f2").astype(np.float64)/base
        ids = np.argmin(abs(ratio[:, None]-np.asarray(MULTIPLIERS)), axis=1)
        counts = np.bincount(ids, minlength=len(MULTIPLIERS))
        selected = np.asarray(MULTIPLIERS)[ids]
        result.append(dict(codec=row["codec"], groups=len(base),
            scale_choice_counts=dict(zip(map(str, MULTIPLIERS), map(int, counts))),
            fraction_outside_registered_grid=float(np.mean(~np.isin(selected, [.9, 1., 1.1]))),
            fraction_outside_registered_range=float(np.mean((selected < .9) | (selected > 1.1))),
            upper_boundary_groups=int(counts[-1]), lower_boundary_groups=int(counts[0])))
    dump(out/"audits/scale-grid/choices.json", result)


@torch.inference_mode()
def functional_audit(out):
    from tokenizers import Tokenizer
    from experiments.evaluation.seedlm_model import calibration, load_model, perplexity, token_ids
    torch.set_num_threads(2)
    dest = out/"audits/scale-grid"
    rows = json.loads((dest/"measurements.json").read_text())
    base = min([r for r in rows if r["codec"].startswith("wide-trellis-") and r["total_bpw"] <= 2.10], key=lambda r:r["nmse"])
    candidate = next(r for r in rows if r["codec"] == "wide-rht16-trellis")
    model = load_model(Path("data/smollm2-135m.safetensors"), Path("data/smollm2"), torch.float16).cuda()
    tokenizer = Tokenizer.from_file("data/smollm2/tokenizer.json")
    validation = token_ids(Path("data/smollm2"), "validation", tokenizer)[:2048]
    inputs = calibration(model, validation, 512, torch.device("cuda"), layers=[0])[0, "o_proj"][1024:2048].astype(np.float64)
    original = Weights(Path("data/smollm2-135m.safetensors")).get(0, "o_proj").astype(np.float64)
    test = token_ids(Path("data/smollm2"), "test", tokenizer)[:4096]
    loss, count = perplexity(model, test, 512, 4, device="cuda")
    results = [dict(codec="dense", nll=loss, perplexity=float(np.exp(loss)), scored_tokens=count)]
    module = model.model.layers[0].self_attn.o_proj
    saved = module.weight
    h = inputs.T@inputs/len(inputs)
    energy = float(np.sum((inputs@original.T)**2))
    try:
        for row in (base, candidate):
            restored = decode(read_stream(out/row["stream"]))
            delta = restored.astype(np.float64)-original
            direct = float(np.sum((inputs@delta.T)**2))
            trace = float(np.sum((delta@h)*delta)*len(inputs))
            np.testing.assert_allclose(direct, trace, rtol=2e-11, atol=1e-12)
            module.weight = torch.nn.Parameter(torch.from_numpy(restored).to(device="cuda", dtype=saved.dtype), requires_grad=False)
            loss, count = perplexity(model, test, 512, 4, device="cuda")
            results.append(dict(codec=row["codec"], weight_nmse=row["nmse"], total_bpw=row["total_bpw"],
                heldout_output_nmse=direct/energy, output_sse=direct, output_energy=energy, trace_sse=trace,
                nll=loss, perplexity=float(np.exp(loss)), scored_tokens=count))
    finally:
        module.weight = saved
    dump(dest/"functional.json", dict(status="PASS", results=results, context=512, tokens=4096,
        activation_split="validation tokens1024:2048; fixed dense inputs", source="SmolLM2 layer0 attention o_proj",
        scope="post-freeze development robustness; baseline chosen using weight MSE only; no confirmation or NLL tuning",
        limitation="one-layer replacement, no full-model compression or inference-speed claim"))


def run(out):
    dest = out/"audits/scale-grid"
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((out/"manifest.json").read_text())
    x = Weights(Path("data/smollm2-135m.safetensors")).get(0, "o_proj")
    rows = []
    context = dict(matrix="smollm2-l00-o-proj-scale-audit", source="original", seed=0,
                   split="development-robustness", model="smollm2", layer=0, projection="o_proj", coverage="full")
    cases = {f"wide-trellis-{name}": lambda spec=spec: codecs.trellis(x, spec, multipliers=MULTIPLIERS)
             for name, spec in manifest["frozen_maps"].items()}
    for geometry in ("rht16", "dct16"):
        cases[f"wide-{geometry}-trellis"] = lambda g=geometry: codecs.trellis(x, geometry=g, multipliers=MULTIPLIERS)
    dump(dest/"plan.json", dict(status="frozen-before-audit", matrix=context["matrix"], scale_multipliers=MULTIPLIERS,
        reason="registered scale grid0.9/1.0/1.1RMS may handicap local coding of outliers",
        selection="all6 frozen maps, unchanged codec/rate; target-only encoding; no NLL or confirmation used to fit scales",
        status_in_study="exploratory post-freeze robustness check, not added to primary confirmation"))
    for name, function in cases.items():
        start = time.perf_counter()
        payload = function()
        row = record(out, context, name, payload, x, time.perf_counter()-start)
        rows.append(row)
        print(name, row["nmse"], row["total_bpw"], flush=True)
    dump(dest/"measurements.json", rows)
    scale_choices(out, x, rows)
    baseline = min([r for r in rows if r["codec"].startswith("wide-trellis-") and r["total_bpw"] <= 2.10], key=lambda r:r["nmse"])
    candidate = next(r for r in rows if r["codec"] == "wide-rht16-trellis")
    dump(dest/"summary.json", dict(status="PASS", baseline=baseline["codec"], baseline_nmse=baseline["nmse"], baseline_bpw=baseline["total_bpw"],
        rht_nmse=candidate["nmse"], rht_bpw=candidate["total_bpw"],
        rht_relative_gain=(baseline["nmse"]-candidate["nmse"])/baseline["nmse"],
        rate_matched=abs(baseline["total_bpw"]-candidate["total_bpw"]) <= .02,
        scope="development-only sensitivity; original frozen primary results retained"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--functional", action="store_true")
    args = parser.parse_args()
    (functional_audit if args.functional else run)(args.out)
