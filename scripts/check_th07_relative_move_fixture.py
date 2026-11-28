"""Exercise the untrained relative head on signed original pixels without direction labels."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from scripts.fit_th07_focus_only import write
from scripts.fit_th07_relative_move_advantage import INITIAL_CREDITS, handoff_pose_initializer
from scripts.th07_relative_move_advantage import RelativeMoveAdvantage, predicted_outputs, standardized_actions
from scripts.th07_retail_fragment_intake import PARENT, require, sha


SEED=21771242
ADMISSION="69ad8b64d471477971f1b1fdc436e33d752752fba92710500768f6b956f1e729"
ARCHIVE="d4f7e1ccbe9bb66dd7bd9d4a10aab20d992b173827273d7f29f66c996a4a6ddb"


def run(args):
    torch.set_num_threads(2)
    original=args.original
    receipt=original/"color-qualification.json"
    archive=original/f"original-rgb-shadow-{SEED}.tar.zst"
    require(sha(receipt)==ADMISSION and sha(archive)==ARCHIVE and sha(args.parent)==PARENT,"Archived original fixture changed")
    qualification=json.loads(receipt.read_bytes())
    images=original/"aligned-rgb96-and-xy.npz"
    require(sha(images)==qualification["outputs_sha256"][images.name],"Physical color inputs changed")
    raw=subprocess.check_output(["tar","-xOf",str(archive),f"record/{SEED}-parent/policy-trace.npz"])
    require(hashlib.sha256(raw).hexdigest()==qualification["policy_trace_sha256"],"Actual original grayscale inputs changed")
    with np.load(images,allow_pickle=False) as c, np.load(io.BytesIO(raw),allow_pickle=False) as g:
        ticks=c["native_tick"]
        require(np.array_equal(ticks,g["native_tick"]) and np.array_equal(c["camera_ns"],g["camera_ns"]),"Different original camera chronologies")
        exact=np.r_[False,np.diff(ticks)==4] & c["source_xy_valid"] & (c["player_state"]==0)
        where=np.flatnonzero(exact)
        choose=where[np.linspace(0,len(where)-1,16,dtype=np.int64)]
        rgb=torch.from_numpy(c["rgb"][choose])
        now=torch.from_numpy(g["frames"][choose]).float()/255
        previous=torch.from_numpy(g["frames"][choose-1]).float()/255
        legacy=torch.stack((now,(now-previous).abs()),1)
    torch.manual_seed(21773001)
    head=RelativeMoveAdvantage().eval()
    initializer,pose_proof=handoff_pose_initializer(args.pose_initializer,args.pose_initializer_sha256,set())
    if initializer is not None:
        untouched={key:value.clone() for key,value in head.state_dict().items() if not key.startswith(("visual.","pose."))}
        for module,state in initializer.items():
            getattr(head,module).load_state_dict(state,strict=True)
        require(all(torch.equal(v,head.state_dict()[k]) for k,v in untouched.items()),"Pose checkpoint overwrote a direction parameter")
        validation=pose_proof["validation_credit_ids"][0]
        try:
            handoff_pose_initializer(args.pose_initializer,args.pose_initializer_sha256,INITIAL_CREDITS|{validation})
        except ValueError as error:
            require("overlaps" in str(error),"Shared pose origin returned an unexpected error")
        else:
            raise ValueError("A shared pose validation origin escaped the separation guard")
        pose_proof.update(nonpose_parameters_unchanged=True,actual_overlap_rejected=validation)
    base=torch.jit.load(str(args.parent),map_location="cpu").eval()
    with torch.inference_mode():
        normal=base(legacy)
        estimate,pose,heat=head(rgb)
        pair=predicted_outputs(normal,estimate)
        script=torch.jit.script(head)
        assert all(torch.equal(a,b) for a,b in zip(script(rgb),(estimate,pose,heat),strict=True))
        require(estimate.shape==(16,9) and pose.shape==(16,2) and heat.shape==(16,168)
                and all(torch.isfinite(x).all() for x in (estimate,pose,heat,*pair))
                and all(n is o for n,o in zip(pair[1:],normal[1:],strict=True)),"Untrained head fixture violated the inference ABI")
        norm=standardized_actions(estimate)
        require(norm.mean(1).abs().max()<1e-6
                and torch.allclose(pair[0]-normal[0],.25*norm,atol=1e-6,rtol=0),"Direction logit transform adds a uniform or malformed shift")
    report=dict(status="actual original image fixture passed",source_seed=SEED,source_archive_sha256=ARCHIVE,source_fixture_receipt_sha256=ADMISSION,
                model_code_sha256=sha(Path(__file__).with_name("th07_relative_move_advantage.py")), fixture_code_sha256=sha(Path(__file__)),
                actor_sha256=PARENT,real_rgb_input_rows=len(choose),original_ticks=ticks[choose].tolist(),
                parameters=sum(p.numel() for p in head.parameters()),head_shapes=[list(x.shape) for x in (estimate,pose,heat)],
                parent_nonmovement_outputs_unchanged=True,direction_head_update_count=0,code_path_torchscript_exact=True,
                pose_initializer=pose_proof,
                real_branch_labels_used=0,optimizer_updates=0,original_policy_deployments=0)
    write(args.output,report)
    print(json.dumps(report))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("original","parent","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--pose-initializer",type=Path)
    parser.add_argument("--pose-initializer-sha256")
    run(parser.parse_args())
