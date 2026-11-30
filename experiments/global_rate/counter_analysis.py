"""Installed-SDK counter units and scope, independently checked against launches."""

from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from experiments.structure.study import dump


def run(out):
    dest=out/"hardware/profiler"
    marker=dest/"status.json"
    if not marker.exists():return dict(status="NOT RUN")
    status=json.loads(marker.read_text())
    records=[]
    projections=[]
    wave_checks=[]
    empty=[]
    stale=[]
    seen=set()
    additive={"SQ_WAVES","SQ_INSTS_VALU","SQ_INSTS_MFMA","SQ_INSTS_VMEM","SQ_INSTS_LDS",
        "SQ_INSTS_SALU","SQ_INSTS_FLAT","SQ_BUSY_CU_CYCLES","SQ_LDS_BANK_CONFLICT",
        "SQ_WAIT_INST_ANY","SQ_WAIT_INST_LDS","TCC_HIT","TCC_MISS","FETCH_SIZE","WRITE_SIZE",
        "TCC_EA0_RDREQ_DRAM","TCC_EA0_RDREQ_32B","MfmaFlopsF16"}
    for attempt in status.get("attempts",[]):
        if attempt.get("returncode")!=0:continue
        command=attempt["command"]
        directory=Path(command[command.index("--output-directory")+1])
        files=sorted(directory.rglob("*counter_collection.csv"),key=lambda p:p.stat().st_mtime)
        # A user interruption can leave a flushed but uncommitted capture in
        # a retry directory. The successful resumed invocation writes last.
        if len(files)>1:
            stale.extend(str(p.relative_to(out)) for p in files[:-1])
            files=files[-1:]
        for path in files:
            if str(path) in seen:continue
            seen.add(str(path))
            with path.open() as handle:rows=list(csv.DictReader(handle))
            if not rows:
                empty.append(str(path.relative_to(out)))
                continue
            groups=defaultdict(list)
            for row in rows:
                groups[row["Kernel_Name"],row["Counter_Name"]].append(row)
                if row["Counter_Name"]=="SQ_WAVES":
                    actual=float(row["Counter_Value"])
                    expected=int(row["Grid_Size"])/64
                    wave_checks.append(dict(file=str(path.relative_to(out)),dispatch=row["Dispatch_Id"],
                        actual=actual,expected_from_grid_and_wave64=expected,passes=abs(actual-expected)<.5))
            sums=defaultdict(list)
            for (kernel,counter),points in groups.items():
                points=sorted(points,key=lambda r:int(r["Start_Timestamp"]))
                # workload() performs one warmup call before ten measured
                # repeats. Streaming traverses distinct matrices, without it.
                excluded=0 if attempt.get("streaming",False) else 1
                used=points[excluded:]
                values=np.asarray([float(r["Counter_Value"]) for r in used])
                finite=values[np.isfinite(values)]
                mean=float(np.mean(finite)) if len(finite) else None
                entry=dict(map=attempt["name"],path=attempt["path"],cache="streaming" if attempt.get("streaming",False) else "warm-repeated",
                    kernel=kernel,counter=counter,raw_dispatches=len(points),excluded_warmup_dispatches=excluded,
                    dispatches=len(used),finite_dispatches=len(finite),mean=mean,
                    median=float(np.median(finite)) if len(finite) else None,
                    min=float(np.min(finite)) if len(finite) else None,max=float(np.max(finite)) if len(finite) else None,
                    file=str(path.relative_to(out)),runtime_resource_fields={k:sorted({r[k] for r in points}) for k in ("VGPR_Count","Accum_VGPR_Count","SGPR_Count","LDS_Block_Size","Scratch_Size")})
                records.append(entry)
                if mean is not None and counter in additive:sums[counter].append(entry)
            for counter,components in sums.items():
                count={r["finite_dispatches"] for r in components}
                valid=len(count)==1 and all(r["finite_dispatches"]==r["dispatches"] for r in components)
                total=sum(r["mean"] for r in components) if valid else None
                point=dict(map=attempt["name"],path=attempt["path"],cache="streaming" if attempt.get("streaming",False) else "warm-repeated",
                    counter=counter,mean_per_logical_projection=total,paired_component_counts_valid=valid,
                    components=[r["kernel"] for r in components],file=str(path.relative_to(out)))
                if total is not None and counter in ("FETCH_SIZE","WRITE_SIZE"):
                    point["sdk_video_memory_bytes_per_projection"]=1024*total
                    point["units"]="installed SDK expression divides bytes by1024; EA/video-memory traffic, not automatically exact HBM"
                if total is not None and counter=="TCC_EA0_RDREQ_DRAM":
                    point["documented_dram_request_byte_bounds"]=[32*total,64*total]
                    point["units"]="documented32or64byte requests destined forDRAM; bounds, not exact byte count; CSV aggregate scope"
                projections.append(point)
    result=dict(status="ANALYZED" if records else "NOT MEASURED",collection_status=status.get("status"),
        records=records,per_projection=projections,wave_aggregation_check=dict(dispatches=len(wave_checks),
            all_pass=bool(wave_checks) and all(r["passes"] for r in wave_checks),records=wave_checks,
            interpretation="raw summed SQ_WAVES matches launched threads/64, including reduction; do not divide these CSV totals by eightXCCs"),
        successful_captures_without_counter_rows=empty,stale_retry_counter_files_excluded=stale,
        limits=["only successful counter CSVs are analyzed; missing/failed metrics are not zero",
            "batch1 on4096x4096 only; other token counts/shapes have timing and ISA, not dynamic counters",
            "occupancy/utilization metrics remain per-kernel with installed formulas, never summed as cycle attribution",
            "profiled replay traffic is separate from unprofiled timing; no direct achieved-HBM-bandwidth claim from mixing them",
            "DRAM request bounds use documented32/64byte requests; global32byte-request count is not assumed to be the DRAM-only subset"])
    dump(dest/"normalized.json",result)
    return dict(status=result["status"],collection_status=result["collection_status"],counter_rows=len(records),
        wave_aggregation_check=result["wave_aggregation_check"]["all_pass"],artifact=str((dest/"normalized.json").relative_to(out)))
