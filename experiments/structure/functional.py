"""Dense-input output diagnostics; optional one-layer NLL after an operational gain."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from experiments.evaluation.seedlm_model import calibration, load_model, perplexity, token_ids
from experiments.manifests.weights import PROJECTIONS, Weights
from experiments.structure.decoder import decode, frame
from experiments.structure.study import array_sha, dump, sha
from experiments.structure.storage import read_stream


@torch.inference_mode()
def run(out):
    torch.set_num_threads(2)
    model = load_model(Path("data/smollm2-135m.safetensors"), Path("data/smollm2"), torch.float16).cuda()
    tokenizer = Tokenizer.from_file("data/smollm2/tokenizer.json")
    validation = token_ids(Path("data/smollm2"), "validation", tokenizer)[:2048]
    if len(validation) != 2048:
        raise ValueError("insufficient fixed validation token panel")
    manifest = json.loads((out/"manifest.json").read_text())
    items = [r for r in manifest["matrices"] if r["model"] == "smollm2" and r["id"] in manifest["pilot"]["full_projection_ids"]]
    layers = sorted({r["layer"] for r in items})
    # First1024 activations are calibration; second1024 are disjoint held-out rows.
    activations = calibration(model, validation, 512, torch.device("cuda"), layers=layers)
    reader = Weights(Path("data/smollm2-135m.safetensors"))
    result, selected = [], []
    for item in items:
        full = json.loads((out/"full"/f"{item['id']}.json").read_text())["results"]
        rows = [r for r in full if r["source"] == "original" and r["total_bpw"] <= 2.10]
        local = [r for r in rows if r["codec"].startswith(("scalar-", "trellis-", "vq-"))]
        baseline = min(local, key=lambda r: r["nmse"])
        challengers = [r for r in rows if r not in local]
        original = reader.get(item["layer"], item["projection"]).astype(np.float64)
        inputs = activations[item["layer"], item["projection"]].astype(np.float64)
        inputs_train, inputs_test = inputs[:1024], inputs[1024:2048]
        for row in [baseline, *challengers]:
            restored = decode(read_stream(out/row["stream"])).astype(np.float64)
            error = restored-original
            entry = dict(matrix=item["id"], model="smollm2", layer=item["layer"], projection=item["projection"],
                         split=item["split"], codec=row["codec"], is_baseline=row is baseline,
                         weight_nmse=row["nmse"], total_bpw=row["total_bpw"], baseline=baseline["codec"],
                         weight_relative_gain=(baseline["nmse"]-row["nmse"])/baseline["nmse"],
                         rate_matched=abs(row["total_bpw"]-baseline["total_bpw"]) <= .02)
            for name, values in (("calibration", inputs_train), ("heldout", inputs_test)):
                row_error = np.sum((values@error.T)**2, axis=0)
                row_energy = np.sum((values@original.T)**2, axis=0)
                direct_error = float(np.sum(row_error))
                direct_energy = float(np.sum(row_energy))
                h = values.T@values/len(values)
                trace_rows = np.sum((error@h)*error, axis=1)*len(values)
                trace = float(np.sum(trace_rows))
                np.testing.assert_allclose(trace, direct_error, rtol=2e-11, atol=1e-12)
                np.testing.assert_allclose(trace_rows, row_error, rtol=2e-11, atol=1e-12)
                row_nmse = np.divide(row_error, row_energy, out=np.full(len(row_error), np.nan), where=row_energy != 0)
                defined = row_nmse[np.isfinite(row_nmse)]
                rows_path = out/"functional-rows"/f"{item['id']}-{row['codec']}-{name}.npz"
                rows_path.parent.mkdir(exist_ok=True)
                np.savez_compressed(rows_path, output_sse=row_error, output_energy=row_energy, output_nmse=row_nmse, trace_sse=trace_rows)
                entry[name] = dict(samples=len(values), input_sha256=array_sha(values), output_sse=direct_error,
                                   output_energy=direct_energy, output_nmse=direct_error/direct_energy if direct_energy else None,
                                   independently_checked_trace_sse=trace, per_row_artifact=str(rows_path.relative_to(out)),
                                   row_nmse_median=float(np.median(defined)) if len(defined) else None,
                                   row_nmse_p95=float(np.quantile(defined, .95)) if len(defined) else None)
            result.append(entry)
            if row is not baseline and entry["weight_relative_gain"] >= .10 and entry["rate_matched"]:
                selected.append((item, row, baseline))
    # Identity stream and one-layer dense logits must agree before any NLL measurement.
    identity_item = items[0]
    group = PROJECTIONS[identity_item["projection"]]
    module = getattr(getattr(model.model.layers[identity_item["layer"]], group), identity_item["projection"])
    tokens = validation[:64][None].cuda()
    expected = model(tokens, use_cache=False).logits.float().cpu()
    original_param = module.weight
    identity = original_param.detach().cpu().numpy().copy()
    stream = frame(dict(codec="identity", shape=list(identity.shape), dtype="<f2"), [identity.astype("<f2").tobytes()])
    module.weight = torch.nn.Parameter(torch.from_numpy(decode(stream)).to(device="cuda", dtype=original_param.dtype), requires_grad=False)
    observed = model(tokens, use_cache=False).logits.float().cpu()
    module.weight = original_param
    torch.testing.assert_close(expected, observed, rtol=0, atol=0)
    dump(out/"functional.json", dict(status="PASS", model_dtype="float16", activation_capture="fixed dense model inputs, not sequential quantized inputs",
        calibration_tokens=[0, 1024], heldout_tokens=[1024, 2048], text="WikiText2 validation; previously exposed, no blind claim",
        context=512, attention_mask="all valid; no padding", weight_orientation="output,input",
        normalization="H=inputs.T@inputs/samples, uncentered", identity_logit_max_difference=float((expected-observed).abs().max()),
        checkpoint_revision=manifest["models"]["smollm2"]["revision"], config_sha256=sha("data/smollm2/config.json"),
        tokenizer_sha256=sha("data/smollm2/tokenizer.json"), data_sha256=sha("data/smollm2/validation-00000-of-00001.parquet"), results=result))
    # Gate NLL on a development-selected codec showing >=10% operational gain, not confirmation cherry-picking.
    development = [pair for pair in selected if pair[0]["split"] == "development"]
    if not development:
        dump(out/"nll.json", dict(status="NOT RUN", reason="no frozen structural codec has >=10% matched-rate weight gain on a full development projection"))
        return
    frozen = json.loads((out/"full-projection-codecs.json").read_text())
    chosen_name = next((name for name in frozen["structural_codecs"] if any(pair[1]["codec"] == name for pair in development)), None)
    if chosen_name is None:
        raise AssertionError("development candidate missing from frozen family list")
    # Prespecified down-proj layer0 when available; otherwise first development projection in frozen panel.
    candidates = [pair for pair in development if pair[1]["codec"] == chosen_name]
    chosen = next((pair for pair in candidates if pair[0]["layer"] == 0 and pair[0]["projection"] == "down_proj"), candidates[0])
    item, challenger, baseline = chosen
    test = token_ids(Path("data/smollm2"), "test", tokenizer)[:4096]
    if len(test) != 4096:
        raise ValueError("insufficient fixed NLL tokens")
    scores = []
    start = time.perf_counter()
    loss, count = perplexity(model, test, 512, 4, device="cuda")
    scores.append(dict(codec="dense", nll=loss, perplexity=float(np.exp(loss)), scored_tokens=count, seconds=time.perf_counter()-start))
    module = getattr(getattr(model.model.layers[item["layer"]], PROJECTIONS[item["projection"]]), item["projection"])
    saved = module.weight
    try:
        for row in (baseline, challenger):
            decoded = decode(read_stream(out/row["stream"]))
            module.weight = torch.nn.Parameter(torch.from_numpy(decoded).cuda(), requires_grad=False)
            start = time.perf_counter()
            loss, count = perplexity(model, test, 512, 4, device="cuda")
            scores.append(dict(codec=row["codec"], nll=loss, perplexity=float(np.exp(loss)), scored_tokens=count, seconds=time.perf_counter()-start,
                               projection_total_bpw=row["total_bpw"]))
    finally:
        module.weight = saved
    dump(out/"nll.json", dict(status="PASS", matrix=item["id"], dtype="float16", sequence=512, tokens=4096,
        attention_mask="all valid; no padding", label_count=4088, bos=False, windows="8 disjoint512-token windows; last token has no next target",
        text="WikiText2 test; separate from activation calibration, previously exposed in earlier experiments",
        data_sha256=sha("data/smollm2/test-00000-of-00001.parquet"), results=scores,
        limitation="one-layer replacement only; not full-model compression, full native QTIP, or inference timing"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
