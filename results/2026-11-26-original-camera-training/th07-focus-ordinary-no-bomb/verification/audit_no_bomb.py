"""Censor native damage at first actual recorded contact and compare only common valid time."""
from pathlib import Path
import io,tarfile,json,sys
import numpy as np
from verify_ordinary import run as verify
def run(d):
    verify(d)
    positive=json.loads((d/"original-result.json").read_bytes())
    start=positive["initial_tick"]; order=positive["branch_order"]
    base=json.loads((d/"ordinary-full-source-qualification.json").read_bytes())
    entries={}; by_time={}
    with tarfile.open(d/"native-four-branches.tar.gz") as a:
        for arm in order:
            with tarfile.open(fileobj=io.BytesIO(a.extractfile(arm+"/raw.tgz").read())) as b:
                ns={q.name.removeprefix("./"):q for q in b.getmembers()};read=lambda n:b.extractfile(ns[n]).read()
                if "practice-record-prefix.bin" not in ns:
                    entries[arm]={"valid":False,"unproved":"no sealed complete source record"};continue
                stage=np.frombuffer(read("practice-record-prefix.bin")[44:],"<u2").reshape(-1,2)
                c=np.flatnonzero((stage[:,1]&2)!=0)
                first=next((int(t) for t in c if t>start),None)
                hp=np.loadtxt(io.BytesIO(read("health.csv")),delimiter=",",dtype=np.int64,ndmin=2)
                native=np.frombuffer(read("phase-native.bin"),"<i4").reshape(-1,25)
                phases=native[:,23].astype(bool)&~native[:,24].astype(bool)
                raise_tick=(np.flatnonzero(phases[:-1]&phases[1:]&(native[:-1,12]==0)&(native[1:,12]==1))+1)
                stage_bombs=int(((stage[start+1:,0]&2)!=0).sum())
                reads={int(r[0]):r for r in hp if r[0]>=start}
                h0=reads[start]
                lim=min([480+start,int(hp[-1,0])]+([first-1] if first is not None else []))
                one={}
                flags=h0[5];info=native[start]
                for t,r in reads.items():
                    if t>lim:break
                    # -1 denotes no current dialogue; other negative values except -2 are also inactive by original source.
                    msg=int(r[6]); ph=native[t]
                    yes=(phases[t] and ph[9]==0 and ph[11]==0 and ph[12]==0 and ph[13]==2 and ph[14]==1 and ph[15]==0 and
                         int(r[1])==int(h0[1]) and r[2]>0 and r[3]==h0[3] and r[3]>0 and r[4]==h0[4]+(t-start) and
                         int(r[5])&4 and not(int(r[5])&8) and (int(r[5])&16) and not(msg>=0 or msg==-2))
                    if not yes:break
                    one[t]=int(r[2])
                by_time[arm]=one
                entries[arm]=dict(first_raw_contact=first,new_bomb_key_ticks=stage_bombs,new_native_bomb_rises=raise_tick[raise_tick>start].tolist(),
                    first_state=int(info[9]),bomb_active_at_anchor=int(info[12]),flag2_at_anchor=int(flags),raw_gui_msg_at_anchor=int(h0[6]),initial_health=int(h0[2]),
                    initial_max=int(h0[3]),initial_boss_elapsed=int(h0[4]),last_sampled_tick=int(hp[-1,0]),last_contiguously_eligible_damage_tick=max(one,default=None))
    usable=set.intersection(*(set(by_time.get(k,{})) for k in order)); last=max(usable,default=None)
    result=dict(one_anchor=start,strict_natural_duplicate_and_control=base["scientific_focus_contrast_admission"],
                arms=entries,first_common_tick=start,last_common_damage_tick=last,
                common_window_delta_hp={k:by_time[k][start]-by_time[k][last] for k in order} if last is not None and last>start else {},
                formal_damage_comparison=bool(base["scientific_focus_contrast_admission"] and last is not None and last>start and all(entries[k].get("new_bomb_key_ticks")==0 for k in order)),
                caveat="Original HP observed on exact four-tick decisions. A contact inside an interval censors it at its preceding observation. Shots and movement continue to use shared random draws and branch-local pixels.")
    (d/"damage-censoring.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result))
if __name__=="__main__":run(Path(sys.argv[1]))
