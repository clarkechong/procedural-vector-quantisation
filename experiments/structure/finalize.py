"""Final counts, independent-verification gates, immutable provenance and artifact hashes."""

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess

import numpy as np
import scipy
import torch
import triton

from experiments.structure.study import dump, sha


def run(out):
    gates = ("fixtures/gate.json", "fixtures/reference-audit.json", "fixtures/counterfactuals/summary.json",
             "fast-encoder-audit.json", "decoder-verification.json", "artifact-packaging.json",
             "functional.json", "nll.json", "audits/scale-grid/functional.json")
    for name in gates:
        if json.loads((out/name).read_text())["status"] != "PASS":
            raise RuntimeError(f"final verification gate not passed: {name}")
    manifest = json.loads((out/"manifest.json").read_text())
    test_log = out/"verification/repository-tests.log"
    log = test_log.read_text()
    count = re.search(r"Ran (\d+) tests? in ([\d.]+)s", log)
    success = re.search(r"(?m)^OK(?: \(skipped=(\d+)\))?$", log)
    if count is None or success is None:
        raise RuntimeError("repository tests have not passed")
    tests = dict(ran=int(count[1]), skipped=int(success[1] or 0), seconds=float(count[2]), log_sha256=sha(test_log))
    tests["passed"] = tests["ran"]-tests["skipped"]
    geometry = json.loads((out/"geometry-audit/status.json").read_text())
    if geometry["status"] != "PASS" or geometry["matrices"] != len(manifest["matrices"]):
        raise RuntimeError("geometry checks missing from frozen panel")
    if json.loads((out/"analysis/primary-decision.json").read_text())["status"] not in ("PASS", "DOES-NOT-PASS"):
        raise RuntimeError("analysis does not cover the completed frozen panels")
    counts = {}
    for phase in ("pilot", "confirmation", "full", "supplement"):
        records = [json.loads(path.read_text()) for path in (out/phase).glob("*-l*.json")]
        if any(record["status"] != "PASS" for record in records):
            raise RuntimeError(f"incomplete phase: {phase}")
        counts[phase] = dict(matrices=len(records), codec_evaluations=sum(len(record["results"]) for record in records),
                             source_contexts=sum(len({(row["source"], row["seed"]) for row in record["results"]}) for record in records))
    expected = {
        "pilot": dict(matrices=21, codec_evaluations=25872, source_contexts=588),
        "confirmation": dict(matrices=50, codec_evaluations=18200, source_contexts=1400),
        "full": dict(matrices=16, codec_evaluations=460, source_contexts=46),
        "supplement": dict(matrices=21, codec_evaluations=3528, source_contexts=588),
    }
    if counts != expected:
        raise RuntimeError(f"frozen panel has missing matrices: {counts}")
    if json.loads((out/"decoder-verification.json").read_text())["streams"] != 49103:
        raise RuntimeError("independent decoder did not cover every frozen stream")
    subprocess.run(["git", "diff", "--check"], check=True)
    source_files = list(Path("experiments/structure").glob("*.py")) + [Path(name) for name in (
        "experiments/synthesis/computational.py", "experiments/synthesis/trellis_benchmark.py",
        "experiments/reference/qtip/batched_trellis.py", "experiments/reference/qtip/tailbite.py",
        "experiments/reference/qtip/codebooks.py", "experiments/hardware/computational_frontier.py",
        "experiments/manifests/weights.py", "experiments/evaluation/seedlm_model.py",
        "experiments/reporting/pack_structure_artifacts.py")]
    completion = dict(status="complete", completed_utc=datetime.now(timezone.utc).isoformat(),
        experiment=32, counts=counts, primary_decision=json.loads((out/"analysis/primary-decision.json").read_text()),
        functional_status=json.loads((out/"functional.json").read_text())["status"],
        nll=json.loads((out/"nll.json").read_text()),
        source_sha256={str(path): sha(path) for path in sorted(source_files)},
        test_source_sha256={str(path): sha(path) for path in sorted(Path("tests").glob("test_*.py"))},
        tests=tests, tests_sha256=sha("tests/test_structure_compression.py"),
        software=dict(python=platform.python_version(), platform=platform.platform(), numpy=np.__version__,
            scipy=scipy.__version__, torch=torch.__version__, hip=torch.version.hip, triton=triton.__version__,
            packages={name: importlib.metadata.version(name) for name in ("transformers", "tokenizers", "pyarrow", "matplotlib", "safetensors")},
            thread_environment={name: os.environ.get(name) for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}),
        not_run=dict(further_dependency_synthesis="not launched; requires predeclared operational criterion",
                     full_model_quantization="outside this geometry study", hardware_attribution="experiment34 not run; no inference-speed claim",
                     multi_seed_generator_search="experiment31 numerical gate only; policy comparison not run",
                     half_bit_payload="unsupported", d8_k65536_vq="deferred by bounded codec budget"))
    audit = out/"audits/scale-grid/summary.json"
    if audit.exists():
        completion["post_freeze_development_scale_audit"] = json.loads(audit.read_text())
    dump(out/"completion.json", completion)
    if not (out/"frozen-manifest.json").exists():
        shutil.copyfile(out/"manifest.json", out/"frozen-manifest.json")
    manifest.update(status="complete", completed_utc=completion["completed_utc"], completion="completion.json",
                    active_execution_amendment="execution-amendment-before-pilot.json" if (out/"execution-amendment-before-pilot.json").exists() else None,
                    current_source_sha256=completion["source_sha256"],
                    artifact_sha256={str(path.relative_to(out)): sha(path) for path in sorted(out.rglob("*"))
                                     if path.is_file() and path != out/"manifest.json"})
    dump(out/"manifest.json", manifest)
    print(json.dumps(dict(status="complete", counts=counts, artifact_hashes=len(manifest["artifact_sha256"])), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
