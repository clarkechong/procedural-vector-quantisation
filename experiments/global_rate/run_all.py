"""Serialized, resumable execution. GPU timing never overlaps codec encoding."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from experiments.global_rate.common import OUT
from experiments.structure.study import dump, sha


def execute(out,name,args):
    logfile=out/"logs"/(name+".log")
    marker=out/"execution"/(name+".json")
    if marker.exists():
        status=json.loads(marker.read_text())
        if status.get("returncode")==0:
            print("RESUME",name,flush=True)
            return
    logfile.parent.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,*args]
    sources={str(p):sha(p) for p in Path("experiments/global_rate").glob("*.py")}
    start=time.perf_counter()
    print("START",name,datetime.now(timezone.utc).isoformat(),flush=True)
    with logfile.open("w") as handle:
        p=subprocess.run(command,stdout=handle,stderr=subprocess.STDOUT)
    dump(marker,dict(command=command,returncode=p.returncode,seconds=time.perf_counter()-start,
                     end_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sources))
    if p.returncode:
        raise RuntimeError(f"{name} failed: inspect{logfile}")
    print("COMPLETE",name,flush=True)


def run(out,wait_global=False):
    if wait_global:
        print("WAIT existing exclusive global pilot",flush=True)
        while not (out/"rd/global-pilot.json").exists():
            if (out/"timing/global.json").exists():
                raise RuntimeError("global phase exited without decision; inspect current global log")
            time.sleep(5)
    else:
        execute(out,"global",["-m","experiments.global_rate.study","global","--out",str(out)])
    phases=[("rates",["-m","experiments.global_rate.study","rates","--out",str(out)]),
            ("global-confirmation",["-c",f"from pathlib import Path; from experiments.global_rate.conditional import global_confirmation; global_confirmation(Path({str(out)!r}))"]),
            ("rate-confirmation",["-c",f"from pathlib import Path; from experiments.global_rate.conditional import rate_confirmation; rate_confirmation(Path({str(out)!r}))"]),
            ("projection",["-m","experiments.global_rate.study","projection","--out",str(out)]),
            ("hardware",["-m","experiments.global_rate.hardware","--out",str(out)]),
            ("streaming",["-m","experiments.global_rate.streaming","--out",str(out)]),
            ("hardware-payload",["-m","experiments.global_rate.hardware_payload","--out",str(out)]),
            ("native-int4",["-m","experiments.global_rate.native_int4","--out",str(out)]),
            ("profiler",["-m","experiments.global_rate.profile","--out",str(out)]),
            ("search",["-m","experiments.global_rate.search","--out",str(out)]),
            ("analysis-before-map-gate",["-m","experiments.global_rate.analyze","--out",str(out)]),
            ("map-search",["-m","experiments.global_rate.hardware_search","--out",str(out)]),
            ("functional",["-m","experiments.global_rate.functional","--out",str(out)]),
            ("repository-tests",["-m","unittest","discover","-s","tests","-v"]),
            ("analysis",["-m","experiments.global_rate.analyze","--out",str(out)])]
    for name,args in phases:
        execute(out,name,args)
    # Decoder jobs are built only after all actual deployed streams exist.
    jobs=[]
    for p in sorted((out/"rd/records").glob("*.json")):
        row=json.loads(p.read_text())
        jobs.append(dict(stream=str(out/row["stream"]),payload_sha256=row["payload_sha256"],decoded_sha256=row["decoded_sha256"]))
    dump(out/"verification/decoder-jobs.json",jobs)
    execute(out,"cold-decoder",["-m","experiments.global_rate.decoder",str(out/"verification/decoder-jobs.json")])
    dump(out/"verification/decoder-status.json",dict(status="PASS",streams=len(jobs),source_access="denied by fresh process audit",encoder_import="forbidden"))
    execute(out,"analysis-final",["-m","experiments.global_rate.analyze","--out",str(out)])
    dump(out/"ready-for-report.json",dict(status="READY",utc=datetime.now(timezone.utc).isoformat(),remaining="review report/figures and finalize provenance; no commit/push"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--wait-global",action="store_true")
    a=p.parse_args()
    run(a.out,a.wait_global)
