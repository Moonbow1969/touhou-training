"""Evaluate genuine gray/difference inputs on the exact same native collector and RNG."""
from pathlib import Path
import numpy as np,torch,json,hashlib,sys
here=Path.cwd(); plan=json.loads((here/'registration.json').read_bytes());total=plan['target']['horizon_end'];chosen=set(plan['target']['review_camera_ticks'])
torch.set_num_threads(1);model=torch.jit.load(str(here.parent/'parent.ts'),map_location='cpu').eval()
def logrows(p):return [json.loads(x) for x in (p/'decisions.ndjson').read_bytes().splitlines()]
f=logrows(here.parent/'credit');r=logrows(here)
aa=np.memmap(here.parent/'credit/cameras.bin',dtype='u1',mode='r').reshape(-1,46280)
bb=np.memmap(here/'cameras.bin',dtype='u1',mode='r').reshape(-1,46280)
rng=torch.Generator().manual_seed(plan['source_seed'])
def sha(a):return hashlib.sha256(a.tobytes()).hexdigest()
def inference(bank,i):
    raw=bank[i,:10752].reshape(112,96);prev=bank[max(0,i-1),:10752].reshape(112,96)
    a=torch.tensor(raw.copy(),dtype=torch.float32)/255;b=torch.tensor(prev.copy(),dtype=torch.float32)/255
    x=torch.stack([a,(a-b).abs()])[None]
    h=model(x);return h,sha(x.numpy()),sha(raw),sha(prev)
def sample(h,g):return [int(torch.multinomial(t.softmax(1),1,generator=g)) for t in h[:4]]
audit=[];changed=[];strong=[];same_draw=[]
with torch.inference_mode():
    for i in range(min(len(r),len(f))):
        t=r[i]['tick']
        if t>total:break
        assert t==f[i]['tick']==4+4*i
        a,ah,ag,ap=inference(aa,i);g=torch.Generator();g.set_state(rng.get_state())
        actual=sample(a,rng);assert actual==f[i]['sampled']
        b,bh,bg,bp=inference(bb,i);other=sample(b,g)
        if ah!=bh:changed.append(t)
        if actual[0]!=other[0]:same_draw.append(t)
        if a[0].argmax()!=b[0].argmax():strong.append(t)
        if t in chosen:
            audit.append(dict(tick=t,original_current_gray=ag,reconstructed_current_gray=bg,original_previous_gray=ap,reconstructed_previous_gray=bp,previous_clock=max(4,t-4),factual_input_float_sha256=ah,reconstructed_input_float_sha256=bh,exact_rgb=np.array_equal(aa[i,13824:46080],bb[i,13824:46080]),actual_sample=actual,restored_common_rng_sample=other,move_argmax=[int(a[0].argmax()),int(b[0].argmax())],original_logits=[u[0].tolist() for u in a[:4]],reconstructed_logits=[u[0].tolist() for u in b[:4]],movement_total_variation=float((a[0].softmax(1)-b[0].softmax(1)).abs().sum()/2),value=[float(a[4].flatten()[0]),float(b[4].flatten()[0])]))
out=dict(actual_host='accelerator',torch=torch.__version__,role='factual source reforward and counterfactual observation comparison, no action reassigned',rows=min(len(r),len(f)),factual_sample_reproduced_through=t,requested_history=audit,different_actor_input_ticks=changed,different_move_argmax_ticks=strong,different_common_rng_move_sample_ticks=same_draw)
print(json.dumps(out))
