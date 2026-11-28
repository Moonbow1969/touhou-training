"""Compare independent same-snapshot policy playfield and non-policy HUD at every shared native decision."""
from pathlib import Path
import hashlib,json,sys,tarfile
import numpy as np


def audit(case):
    books=[]
    with tarfile.open(case/"native-four-branches.tar.gz") as source:
        for arm in ("learned-focus","repeat-learned-focus"):
            rows=[json.loads(r) for r in source.extractfile(arm+"/decisions.ndjson").read().splitlines()]
            pixels=np.frombuffer(source.extractfile(arm+"/cameras.bin").read(),np.uint8).reshape(-1,14008)
            assert len(rows)==len(pixels)
            for row,raw in zip(rows,pixels):
                assert hashlib.sha256(raw[:13824]).hexdigest()==row["camera_sha256"]
            books.append((rows,pixels))
    (r0,a),(r1,b)=books
    assert [r["tick"] for r in r0]==[r["tick"] for r in r1]
    diff=np.abs(a[:,:13824].astype(np.int16)-b[:,:13824])
    details=[]
    for record,row in zip(diff,r0):
        if record.any():
            gray=record[:10752]
            y,x=np.where(gray.reshape(112,96)>0)
            details.append({"tick":row["tick"],"gray_different_pixels":int((gray>0).sum()),"gray_mae_255":round(float(gray.mean()),6),"gray_max_byte_difference":int(gray.max()),"gray_changed_bbox":None if len(x)==0 else [int(x.min()),int(y.min()),int(x.max()),int(y.max())],"hud_different_bytes":int((record[10752:]>0).sum())})
    report={"source":21772075,"observations":len(r0),"actor_gray_exact_frames":int(np.all(diff[:,:10752]==0,axis=1).sum()),"passive_color_hud_exact_frames":int(np.all(diff[:,10752:]==0,axis=1).sum()),"changed":details,"frozen_combined_camera_qualification":len(details)==0}
    (case/"duplicate-pixel-audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
