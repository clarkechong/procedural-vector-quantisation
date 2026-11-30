"""Resume the allocator correction from persisted candidates, preserving attempts."""
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path("/root/work/procedural-vector-quantisation")
OUT=ROOT/"results/e32g-35/20261129-mi300x"
LOG=ROOT/"runs/e32g-35"
pids=[]
for p in Path("/proc").iterdir():
    if not p.name.isdigit():continue
    try:
        args=[s.decode(errors="replace") for s in (p/"cmdline").read_bytes().split(b"\0") if s]
        if len(args)>1 and "python" in Path(args[0]).name:
            if args[1:4]==["-m","experiments.global_rate.study","global"] or args[1].endswith("/apply_shortlist.py"):
                pids.append(int(p.name))
    except (OSError,IndexError):pass
for pid in pids:
    print("PRESERVED-CANDIDATE INTERRUPT",pid,flush=True)
    os.kill(pid,signal.SIGINT)
for _ in range(60):
    alive=[]
    for pid in pids:
        try:
            if Path(f"/proc/{pid}/stat").read_text().split(")",1)[1].strip().split()[0]!="Z":alive.append(pid)
        except OSError:pass
    if not alive:break
    time.sleep(1)
else:raise RuntimeError("prior encoding did not exit; no overlap launched")
if (OUT/"timing/global.json").exists():
    shutil.copyfile(OUT/"timing/global.json",OUT/"timing/global-development-attempt.json")
if (OUT/"rd/global-pilot-progress.json").exists():
    shutil.copyfile(OUT/"rd/global-pilot-progress.json",OUT/"verification/pre-fixedmode-progress.json")
with (LOG/"global-v2.log").open("w") as h:
    p=subprocess.run([sys.executable,"-m","experiments.global_rate.study","global","--out",str(OUT.relative_to(ROOT))],cwd=ROOT,stdout=h,stderr=subprocess.STDOUT)
if p.returncode:raise RuntimeError("corrected global phase failed")
print("CORRECTED GLOBAL COMPLETE; resume sequential pipeline",flush=True)
with (LOG/"pipeline-resumed.log").open("w") as h:
    p=subprocess.run([sys.executable,"-m","experiments.global_rate.run_all","--out",str(OUT.relative_to(ROOT)),"--wait-global"],cwd=ROOT,stdout=h,stderr=subprocess.STDOUT)
sys.exit(p.returncode)
