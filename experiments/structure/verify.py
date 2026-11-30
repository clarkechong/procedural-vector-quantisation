"""Fresh-process byte-only stream verification, with checkpoint access denied."""

import hashlib
import json
from pathlib import Path
import sys
import resource

import numpy as np

from experiments.structure.decoder import decode
from experiments.structure.storage import read_stream


def main():
    jobs = json.loads(Path(sys.argv[1]).read_text())
    forbidden = ("safetensors", "/data/", "/inputs/", "/controls/")
    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            name = str(args[0])
            if any(part in name for part in forbidden):
                raise PermissionError(f"decoder may not access original/source data: {name}")
    sys.addaudithook(audit)
    for i, job in enumerate(jobs):
        payload = read_stream(job["stream"])
        if "payload_sha256" in job and hashlib.sha256(payload).hexdigest() != job["payload_sha256"]:
            raise AssertionError(f"packed bytes changed: {job['stream']}")
        result = decode(payload)
        observed = hashlib.sha256(np.ascontiguousarray(result).tobytes()).hexdigest()
        if observed != job["sha256"]:
            raise AssertionError(f"independent process mismatch: {job['stream']}")
        if i % 100 == 0:
            print(f"verified {i+1}/{len(jobs)}", flush=True)
    if "experiments.structure.codecs" in sys.modules or "experiments.manifests.weights" in sys.modules:
        raise AssertionError("decoder imported encoder/checkpoint reader")
    print(f"PASS {len(jobs)} streams, checkpoint/source access denied, no encoder import", flush=True)
    print(json.dumps(dict(peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)), flush=True)


if __name__ == "__main__":
    main()
