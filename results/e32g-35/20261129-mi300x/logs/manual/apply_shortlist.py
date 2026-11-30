"""Apply the preregistered shortlist at a completed matrix boundary, preserving work."""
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

def processes(module,phase=None):
    found=[]
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():continue
        try:
            args=(p/"cmdline").read_bytes().split(b"\0")
            decoded=[v.decode(errors="replace") for v in args if v]
            if len(decoded)>2 and "python" in Path(decoded[0]).name and decoded[1:3]==["-m",module] and (phase is None or decoded[3:4]==[phase]):
                found.append(int(p.name))
        except (OSError,IndexError):pass
    return found

def stop(pids):
    for pid in pids:
        print("SAFE CHECKPOINT INTERRUPT",pid,flush=True)
        os.kill(pid,signal.SIGINT)
    for _ in range(60):
        alive=[]
        for pid in pids:
            try:
                state=Path(f"/proc/{pid}/stat").read_text().split(")",1)[1].strip().split()[0]
                if state!="Z":alive.append(pid)
            except OSError:pass
        if not alive:return
        time.sleep(1)
    raise RuntimeError("interrupted phase did not exit; no overlapping GPU work launched")

stop(processes("experiments.global_rate.run_all"))
while True:
    progress=OUT/"rd/global-pilot-progress.json"
    if progress.exists() and len(json.loads(progress.read_text())["results"])==4:
        break
    time.sleep(5)
stop(processes("experiments.global_rate.study","global"))
if (OUT/"timing/global.json").exists():
    shutil.copyfile(OUT/"timing/global.json",OUT/"timing/global-development-attempt.json")
command=[sys.executable,"-m","experiments.global_rate.study","global","--out",str(OUT.relative_to(ROOT))]
with (LOG/"global-controls.log").open("w") as h:
    p=subprocess.run(command,cwd=ROOT,stdout=h,stderr=subprocess.STDOUT)
if p.returncode:raise RuntimeError("shortlisted-control phase failed")
print("SHORTLIST CONTROLS COMPLETE; resume serialized pipeline",flush=True)
with (LOG/"pipeline-resumed.log").open("w") as h:
    p=subprocess.run([sys.executable,"-m","experiments.global_rate.run_all","--out",str(OUT.relative_to(ROOT)),"--wait-global"],cwd=ROOT,stdout=h,stderr=subprocess.STDOUT)
sys.exit(p.returncode)
