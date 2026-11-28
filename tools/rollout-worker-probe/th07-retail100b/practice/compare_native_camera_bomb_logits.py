"""Replay a fixed sample of images through both Bomb-only benchmark checkpoints."""
from collections import defaultdict
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
import torch

def read(path):return json.loads(path.read_bytes())
def sha(path):
    with path.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    args = parser.parse_args()
    S = args.study
    models = {"parent-hud": args.parent, "bomb-only-ppo": args.candidate}
    binding=read(S/"released-binding.json")
    assert {name:sha(p)for name,p in models.items()}==binding["policies"]
    models={k:torch.jit.load(str(p),map_location="cpu").eval() for k,p in models.items()}
    rows=[];sums=defaultdict(lambda:np.zeros(3))
    reference_max=defaultdict(float)
    reg=read(S/"paired-registration.json")
    for row in reg["rows"]:
        for arm in row["order"]:
            tag=f"{row['seed']}-{arm}";base=S/"raw"/tag
            end=read(S/"intake"/(tag+".json"))
            if not end["physical_endpoint_verified"]:continue
            with (base/"controls.csv").open()as f:ctrl=list(csv.DictReader(f))
            with np.load(base/"policy-trace.npz",allow_pickle=False)as z:
                frames=z["frames"]; hud=z["hud_rgb"]; ticks=z["native_tick"]
                assert len(frames)==len(ctrl)==len(ticks)
                indexes=np.arange(0,len(ticks),16)
                actual=ticks[indexes]
                assert all(int(ctrl[int(i)]["tick"])==int(t)for i,t in zip(indexes,actual))
                bombs=np.asarray([int(ctrl[int(i)]["bombs_hud"]) for i in indexes])
                x=frames[indexes].astype(np.float32)/255
                before=frames[np.maximum(0,indexes-1)].astype(np.float32)/255
                field=torch.from_numpy(np.stack((x,np.abs(x-before)),axis=1))
                h=torch.from_numpy(hud[indexes].astype(np.float32)/255)
            score=defaultdict(list); maxima=np.zeros(3)
            with torch.inference_mode():
                for f,hudblock in zip(field.split(32),h.split(32)):
                    forward={k:m(f,hudblock)for k,m in models.items()}
                    for i in range(3):
                        val=float((forward["parent-hud"][i]-forward["bomb-only-ppo"][i]).abs().max());maxima[i]=max(maxima[i],val)
                    for k,v in forward.items():score[k].extend(v[3].softmax(1)[:,1].tolist())
            a=np.array(score["parent-hud"]);b=np.array(score["bomb-only-ppo"])
            for k,mask in (("stocked",bombs>0),("empty",bombs==0)):
                sums[k]+=np.array([mask.sum(),a[mask].sum(),b[mask].sum()])
            for name,val in zip(("movement","focus","shot"),maxima):reference_max[name]=max(reference_max[name],float(val))
            rows.append(dict(tag=tag,rows=len(indexes),stocked_rows=int((bombs>0).sum()),source_sha256=sha(base/"policy-trace.npz"),max_abs_nonbomb_logit_difference=maxima.tolist()))
    agg={key:dict(rows=int(values[0]),mean_parent_bomb_probability=values[1]/max(1,values[0]),mean_candidate_bomb_probability=values[2]/max(1,values[0])) for key,values in sums.items()}
    out=dict(role="held_descriptor",release_sha256=sha(S/"released-binding.json"),source="Every sixteenth original decision (starting with the first) from each prescheduled credit with independently verified terminal. Both models receive the same source camera and true cropped RGB HUD, in identical CPU batches of 32; movement, focus and shot heads compared as raw logits. Conditions use current native number of Bombs. Original training and held schedules remain separate.",first_three_heads_max_abs_difference=reference_max,mean_candidate_by_condition=agg,per_original=rows)
    (S/"same-camera-bomb-policy-comparison.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps({k:out[k] for k in ("first_three_heads_max_abs_difference","mean_candidate_by_condition")}))
if __name__=="__main__":main()
