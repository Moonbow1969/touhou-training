"""Independently reproduce the four sampled original policy heads from archived branch pixels."""
from pathlib import Path
import hashlib,json,torch,numpy as np
torch.set_num_threads(1)
r=Path(".")
plan=json.loads((r/"registration.json").read_bytes())
assert hashlib.sha256((r/"parent.ts").read_bytes()).hexdigest()==plan["pure_visual_parent_sha256"]
model=torch.jit.load("parent.ts",map_location="cpu").eval()
checks={}
for arm in plan["branch_order"]:
    traces=[json.loads(t) for t in (r/arm/"decisions.ndjson").read_text().splitlines()]
    pics=np.fromfile(r/arm/"cameras.bin",np.uint8).reshape(-1,46272)
    rng=torch.Generator();rng.set_state(torch.from_numpy(np.fromfile("presample-rng.bin",np.uint8)))
    prev=torch.from_numpy(np.fromfile("prior-gray.bin",np.uint8).reshape(112,96)).float()/255
    match=total=correct_nonfocus=0
    with torch.inference_mode():
        for trace,flat in zip(traces,pics):
            if "sampled" not in trace:break
            cur=torch.from_numpy(flat[:10752].reshape(112,96)).float()/255
            assert hashlib.sha256(flat[:13824].tobytes()).hexdigest()==trace["camera_sha256"]
            h=model(torch.stack((cur,(cur-prev).abs()))[None])
            action=[int(torch.multinomial(head.softmax(1),1,generator=rng)) for head in h[:4]]
            match+=int(action==trace["sampled"]);total+=1
            move,focus,shot,bomb=action;word=trace["applied_mask"]
            if arm in plan["directions"] and trace["tick"]<traces[0]["tick"]+16:move=plan["directions"][arm]
            expected=(16,0,32)[move//3]|(64,0,128)[move%3]|shot|focus*4
            if arm=="fixed-natural-tape":
                fixed={v["tick"]:v for v in (json.loads(l) for l in (r/"natural"/"decisions.ndjson").read_text().splitlines())}
                expected=fixed[trace["tick"]]["applied_mask"]
            correct_nonfocus+=int(word==expected)
            prev=cur
    checks[arm]=dict(sampled_four_heads_reproduced=match,issued_native_words_reproduced=correct_nonfocus,decisions=total)
(r/"policy-reforward.json").write_text(json.dumps(checks,indent=2)+"\n")
