"""Check availability at the actual send timestamps on an already sealed engineering source."""
import json
from pathlib import Path
import sys
from shadow_camera import take_shadow

def run(raw):
    lines=[json.loads(x) for x in (raw/"display/handoff.ndjson").read_text().splitlines()]
    pictures=(raw/"native/guest-fixed-packets.bin").read_bytes()
    correct=0
    for i,row in enumerate(lines[1:],1):
        t=row["t"];old=pictures[i*13856+32:(i+1)*13856]
        args=dict(directory=raw/"display",native_tick=t,target_ordinal=t-130,previous_word=row["old_word"],
                  ordinary_camera=old,calibration_sha256="engineering-fixture")
        now=take_shadow(**args,action_deadline_ns=row["forward_ns"])
        too_early=take_shadow(**args,action_deadline_ns=row["causal_ready_ns"]-1)
        if (not now.receipt["available"] or now.receipt["fenced_camera_sha256"]!=row["handoff_camera_sha256"]
               or now.receipt["ordinary_camera_sha256"]!=row["actual_raw_camera_sha256"]
               or too_early.receipt.get("available") or too_early.camera is not None):
            raise ValueError("Shadow reader violated original availability or raw camera identity")
        correct+=1
    return dict(physical_source="fence1",verified_at_actual_forward=correct,
                withheld_by_synthetic_one_ns_earlier_cutoff=correct,training_rows=0)
if __name__=="__main__":print(json.dumps(run(Path(sys.argv[1]))))
