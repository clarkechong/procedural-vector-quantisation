"""Resume valid counter captures, prioritizing separate streaming traffic groups."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from experiments.structure.study import dump


def collect(out,run_process):
    dest=out/"hardware/profiler"
    dest.mkdir(parents=True,exist_ok=True)
    path=dest/"attempts.json"
    attempts=json.loads(path.read_text()) if path.exists() else []
    prior=sum(json.loads(p.read_text())["seconds"] for p in (out/"execution").glob("profiler-attempt*.json"))
    started=time.monotonic()
    groups=[["SQ_WAVES","SQ_INSTS_VALU","SQ_INSTS_MFMA"],
        ["SQ_INSTS_VMEM","SQ_INSTS_LDS","SQ_BUSY_CU_CYCLES"],["TCC_HIT","TCC_MISS"],
        ["MeanOccupancyPerCU","MeanOccupancyPerActiveCU"],["OccupancyPercent"],
        ["LDSBankConflict","SQ_LDS_BANK_CONFLICT"],["SQ_WAIT_INST_ANY","SQ_WAIT_INST_LDS"],
        ["SQ_INSTS_SALU","SQ_INSTS_FLAT"],["MfmaFlopsF16","MfmaUtil"],
        ["FETCH_SIZE"],["WRITE_SIZE"],["TCC_EA0_RDREQ_DRAM","TCC_EA0_RDREQ_32B"]]
    traffic=[["FETCH_SIZE"],["WRITE_SIZE"],["TCC_EA0_RDREQ_DRAM","TCC_EA0_RDREQ_32B"]]
    plans=[]
    for counters in traffic:
        for name in ("1mad-opt","e28b-opt"):
            for control in (0,5,6):plans.append(dict(name=name,path=control,counters=counters,streaming=True))
    for counters in groups:
        for name in ("1mad-opt","e28b-opt"):
            for control in (0,5,6):plans.append(dict(name=name,path=control,counters=counters,streaming=False))
    def key(row):return row["name"],row["path"],tuple(row["counters"]),row.get("streaming",False)
    successful={key(r) for r in attempts if r.get("returncode")==0}
    dump(dest/"collection-plan.json",dict(status="frozen before resumed collection",plans=plans,
        prior_reserved_seconds=prior,total_collection_reservation_seconds=900,
        rationale="SDK error38 for combined FETCH_SIZE/WRITE_SIZE; split them and prioritize streaming physical-request evidence, then matched warm controls; valid old captures reused"))
    exhausted=False
    for plan in plans:
        if key(plan) in successful:continue
        remaining=900-prior-2-(time.monotonic()-started)
        if remaining<15:
            exhausted=True
            break
        name,control,counters,streaming=(plan[k] for k in ("name","path","counters","streaming"))
        digest=hashlib.sha256("|".join(counters).encode()).hexdigest()[:8]
        tag=f"{'streaming-' if streaming else ''}{name}-D{control}-{digest}-a{len(attempts):03d}-{time.time_ns()}"
        command=["/opt/rocm/bin/rocprofv3","--pmc",*counters,"--output-format","csv","--output-directory",str(dest/tag),
            "--kernel-include-regex","(gemm|gemv|reduce)","--",sys.executable,"-m","experiments.global_rate.profile",
            "--out",str(out),"--workload","--path",str(control),"--map",name]
        if streaming:command.append("--streaming")
        entry=dict(plan,command=command)
        begin=time.monotonic()
        try:
            result=run_process(command,min(120,remaining))
            (dest/(tag+".stdout.log")).write_text(result.stdout)
            (dest/(tag+".stderr.log")).write_text(result.stderr)
            entry["returncode"]=result.returncode
            if result.returncode==0:successful.add(key(entry))
        except subprocess.TimeoutExpired as exc:
            (dest/(tag+".timeout.log")).write_text(str(exc)+"\n"+(exc.output or "")+"\n"+(exc.stderr or ""))
            entry["status"]="TIMEOUT"
        entry["seconds"]=time.monotonic()-begin
        attempts.append(entry)
        dump(path,attempts)
        print("COUNTERS",name,control,"streaming" if streaming else "warm",counters,entry.get("returncode",entry.get("status")),flush=True)
    files=[]
    for entry in attempts:
        if entry.get("returncode")!=0:continue
        cmd=entry["command"]
        directory=Path(cmd[cmd.index("--output-directory")+1])
        files.extend(str(p.relative_to(out)) for p in directory.rglob("*counter_collection.csv"))
    missing=[p for p in plans if key(p) not in successful]
    dump(dest/"status.json",dict(status="NOT MEASURED" if not files else ("INCONCLUSIVE" if missing else "COLLECTED"),
        csv_files=files,attempts=attempts,unmeasured_groups=missing,budget_exhausted=exhausted,
        reserved_seconds=prior+time.monotonic()-started,
        interpretation="only successful counter CSVs count as data; all unsupported, aborted and timed-out attempts retained; installed units/instance scopes require explicit normalization"))
