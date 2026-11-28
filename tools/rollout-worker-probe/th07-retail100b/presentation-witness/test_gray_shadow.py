"""Check grayscale-only comparison and strict post-rename availability with real historical slots."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
from shadow_camera import take_shadow

def check(raw):
    source=raw/"display"
    handoffs=[json.loads(x) for x in (source/"handoff.ndjson").read_text().splitlines()][1:]
    blob=(raw/"native/guest-fixed-packets.bin").read_bytes()
    covered=0
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        for i,r in enumerate(handoffs,1):
            name=f"slot-{r['ordinal']:03d}"
            shutil.copyfile(source/(name+".bin"),out/(name+".bin"))
            at=r["forward_ns"]
            args=dict(directory=out,native_tick=r["t"],target_ordinal=r["ordinal"],previous_word=r["old_word"],
                      action_deadline_ns=at,ordinary_camera=blob[i*13856+32:i*13856+32+10752],
                      calibration_sha256="historical-tested-ordinal",verify_file_publication=True)
            assert not take_shadow(**args).receipt["available"]
            proof=out/(name+".published")
            proof.write_text(str(at+1))
            assert not take_shadow(**args).receipt["available"]
            proof.write_text(str(at))
            good=take_shadow(**args)
            assert good.camera is not None and good.receipt["comparison_bytes"]==10752
            assert good.receipt["same_as_ordinary"]==(good.camera[:10752]==args["ordinary_camera"])
            covered+=1
    return covered

if __name__=="__main__": print(check(Path(sys.argv[1])))
