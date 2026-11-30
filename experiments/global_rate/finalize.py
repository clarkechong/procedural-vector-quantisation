"""Close a reviewed follow-up run without changing Experiment32 or git history."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

from experiments.global_rate.common import OUT, OLD
from experiments.structure.study import dump, sha
from experiments.global_rate.decoder import byte_ledger


def run(out,report):
    if not report.exists() or len(report.read_text())<1500:
        raise ValueError("reviewed report required")
    if not (out/"ready-for-report.json").exists():
        raise ValueError("pipeline not complete")
    required=("verification/planted.json","verification/scale-policy.json","verification/native-components.json",
              "verification/hardware-fixtures.json","verification/scaled-state-byte-parity.json","verification/decoder-status.json","decision.json")
    checks={}
    for name in required:
        value=json.loads((out/name).read_text())
        if value["status"] not in ("PASS","COMPLETE"):
            raise ValueError(f"gate not verified:{name}")
        checks[name]=value["status"]
    frozen=json.loads((out/"frozen-manifest.json").read_text())
    if sha(OLD/"manifest.json")!=frozen["old_manifest_sha256"] or sha(OLD/"completion.json")!=frozen["old_completion_sha256"]:
        raise ValueError("immutable E32 record changed")
    old=json.loads((OLD/"manifest.json").read_text())
    for name,expected in old["artifact_sha256"].items():
        if sha(OLD/name)!=expected:raise ValueError(f"E32 artifact changed:{name}")
    preserved_sources={name:expected for name,expected in frozen["source_sha256"].items()
                       if not name.startswith("experiments/global_rate/")}
    for name,expected in preserved_sources.items():
        if sha(Path(name))!=expected:raise ValueError(f"preexisting experiment source changed:{name}")
    for name,details in frozen["checkpoint_files"].items():
        if sha(Path(name))!=details["sha256"]:raise ValueError(f"checkpoint changed:{name}")
    tests=(out/"logs/repository-tests.log").read_text()
    if not re.search(r"\nOK(?:\s|$)",tests):raise ValueError("repository tests not passed")
    totals=re.search(r"Ran (\d+) tests? in ([\d.]+)s",tests)
    skips=[line.strip() for line in tests.splitlines() if "skipped '" in line]
    if totals is None:raise ValueError("missing test totals")
    for p in (out/"rd/records").glob("*.json"):
        row=json.loads(p.read_text())
        changed=False
        if row.get("seconds")==0:
            row["seconds"]=None
            row["individual_encoder_timing"]="NOT MEASURED individually; enclosing phase wall retained"
            changed=True
        if "recursive_byte_ledger" not in row:
            row["recursive_byte_ledger"]=byte_ledger((out/row["stream"]).read_bytes())
            changed=True
        if changed:
            dump(p,row)
    # Rebuild CSV and plots after normalizing old timing fields so exported
    # measurements cannot turn an unmeasured individual timing into zero.
    from experiments.global_rate.analyze import run as analyze
    analyze(out)
    # Preserve early manually launched logs as provenance without overwriting
    # the independently serialized phase logs.
    manual=Path("runs/e32g-35")
    for p in manual.glob("*.log"):
        if p.name=="pipeline.log":continue
        target=out/"logs/manual"/p.name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,target)
    for p in manual.glob("*.json"):
        target=out/"logs/manual"/p.name
        shutil.copyfile(p,target)
    for p in manual.glob("*.py"):
        shutil.copyfile(p,out/"logs/manual"/p.name)
    current={str(p):sha(p) for p in sorted(Path("experiments").rglob("*.py"))}
    current.update({str(p):sha(p) for p in sorted(Path("tests").glob("*.py"))})
    artifacts={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file() and p not in (out/"manifest.json",out/"completion.json")}
    largest=max((p.stat().st_size,str(p.relative_to(out))) for p in out.rglob("*") if p.is_file())
    completion=dict(status="complete",utc=datetime.now(timezone.utc).isoformat(),verification=checks,
        verified_streams=json.loads((out/"verification/decoder-status.json").read_text())["streams"],
        tests=dict(ran=int(totals[1]),seconds=float(totals[2]),skip_reasons=skips),
        source_sha256=current,report=str(report),report_sha256=sha(report),
        e32_preserved=dict(old_manifest_sha256=frozen["old_manifest_sha256"],old_artifacts_reverified=len(old["artifact_sha256"]),
                           preexisting_sources_reverified=len(preserved_sources),checkpoint_files_reverified=len(frozen["checkpoint_files"])),
        artifact_count=len(artifacts),largest_artifact=dict(bytes=largest[0],path=largest[1]),
        git_actions="no commit or push",scope="per-branchPASS/FAIL/INCONCLUSIVE/NOTRUN in decision/report; completed execution does not imply research gates passed")
    dump(out/"completion.json",completion)
    dump(out/"manifest.json",dict(status="complete",frozen_manifest_sha256=sha(out/"frozen-manifest.json"),completion_sha256=sha(out/"completion.json"),
        artifact_sha256=artifacts,current_source_sha256=current,report_sha256=sha(report)))
    print("FINALIZED",len(artifacts),"artifacts",completion["verified_streams"],"streams",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--report",type=Path,default=Path("docs/studies/e32g-35-global-rate-hardware.md"))
    a=p.parse_args()
    run(a.out,a.report)
