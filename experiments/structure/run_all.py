"""Sequential reproduction entrypoint for the bounded, gated Experiment32 study."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    logs = out/"logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MPLCONFIGDIR="/tmp/mpl-e32")
    commands = json.loads((out/"reproduction-commands.json").read_text()) if (out/"reproduction-commands.json").exists() else []
    def execute(label, arguments, completed=None):
        if completed is not None and (out/completed).exists():
            return
        command = [sys.executable, "-m", *arguments, "--out", str(out)]
        commands.append(dict(label=label, command=command))
        (out/"reproduction-commands.json").write_text(json.dumps(commands, indent=2)+"\n")
        print(label, flush=True)
        if label == "finalize":
            # Its manifest hashes every artifact; no log may keep growing afterward.
            subprocess.run(command, env=env, check=True)
            return
        with (logs/f"{label}.log").open("w") as handle:
            subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
    execute("freeze", ["experiments.structure.study", "freeze"], "manifest.json")
    execute("fixtures", ["experiments.structure.study", "fixtures"], "fixtures/gate.json")
    if json.loads((out/"fixtures/gate.json").read_text())["status"] != "PASS":
        raise RuntimeError("fixture gate failed; real-weight pipeline remains closed")
    execute("reference-audit", ["experiments.structure.reference_audit"], "fixtures/reference-audit.json")
    execute("counterfactual-power", ["experiments.structure.fixture_controls"], "fixtures/counterfactuals/summary.json")
    execute("mathematical-audits", ["experiments.structure.mathematical_audits"])
    execute("original-encoder-throughput", ["experiments.structure.encoding_probe"], "encoder-throughput-probe.json")
    execute("fast-encoder-audit", ["experiments.structure.audit_fast_encoder"], "fast-encoder-audit.json")
    execute("pilot", ["experiments.structure.study", "pilot"], "pilot/runtime.json")
    execute("supplement", ["experiments.structure.supplement"])
    execute("selection", ["experiments.structure.study", "select"], "selection.json")
    execute("confirmation", ["experiments.structure.study", "confirmation"], "confirmation/runtime.json")
    execute("full-projections", ["experiments.structure.study", "full"], "full/runtime.json")
    execute("functional", ["experiments.structure.functional"], "functional.json")
    execute("scale-robustness", ["experiments.structure.scale_robustness"], "audits/scale-grid/summary.json")
    execute("scale-functional", ["experiments.structure.scale_robustness", "--functional"], "audits/scale-grid/functional.json")
    execute("geometry-audit", ["experiments.structure.geometry_audit"])
    execute("analysis", ["experiments.structure.analyze"])
    execute("diagnostic-plots", ["experiments.structure.diagnostic_plots"])
    command = [sys.executable, "-m", "unittest", "discover", "-s", "tests"]
    (out/"verification").mkdir(exist_ok=True)
    commands.append(dict(label="repository-tests", command=command))
    (out/"reproduction-commands.json").write_text(json.dumps(commands, indent=2)+"\n")
    with (out/"verification/repository-tests.log").open("w") as handle:
        subprocess.run(command, env=dict(env, QTIP_SOURCE="/tmp/qtip-official"), stdout=handle, stderr=subprocess.STDOUT, check=True)
    if not (out/"artifact-packaging.json").exists():
        execute("archive", ["experiments.reporting.pack_structure_artifacts"])
    execute("clean-decoder", ["experiments.structure.study", "verify"])
    execute("finalize", ["experiments.structure.finalize"])


if __name__ == "__main__":
    main()
