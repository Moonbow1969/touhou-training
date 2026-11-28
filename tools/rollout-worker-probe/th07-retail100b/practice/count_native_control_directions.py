"""Count controls actually consumed by original TH07 within independently verified playable endpoints."""
from collections import Counter
from pathlib import Path
import csv,hashlib,json,sys
DIRS=["up-left","up","up-right","left","neutral","right","down-left","down","down-right"]
def read(p):return json.loads(p.read_bytes())
def sha(p):
    with p.open("rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main(d):
    reg=read(d/"paired-registration.json");counts={a:Counter()for a in reg["arms"]};cases=[]
    for row in reg["rows"]:
        for arm in row["order"]:
            tag=f"{row['seed']}-{arm}";p=d/"intake"/(tag+".json");s=read(p)
            if not s["physical_endpoint_verified"]:continue
            raw=d/"raw"/tag/"native-input.csv";start=s["first_native_tick"];stop=s["final_native_tick"];words={}
            with raw.open()as f:
                for r in csv.DictReader(f):
                    tick=int(r["tick"]);word=int(r["word"])
                    if int(r["stage"])!=1 or int(r["flags"])!=5 or int(r["continues"]) or int(r["retry"]) or not start<=tick<=stop:continue
                    if word!=int(r["record_slot"]):continue
                    if tick in words and words[tick]!=word:raise ValueError("Conflicting native-record key at same original tick")
                    words[tick]=word
            obs=Counter()
            for word in words.values():
                dy=bool(word&32)-bool(word&16);dx=bool(word&128)-bool(word&64)
                assert word&48!=48 and word&192!=192
                obs[DIRS[(dy+1)*3+dx+1]]+=1
                for name,bit in (("shoot",1),("bomb",2),("focus",4)):obs[name]+=bool(word&bit)
            obs["observed_ticks"]=len(words);counts[arm].update(obs)
            cases.append(dict(seed=row["seed"],arm=arm,counts=dict(obs),native_input_sha256=sha(raw),receipt_sha256=sha(p)))
    report=dict(definition="Each native Stage1 tick with practice flags 5, no continue/retry, observed consumed word==record_slot, within independently confirmed first/last playable clocks. Duplicate polls counted once; unavailable ticks excluded. Direction totals partition these native ticks, and other heads can be simultaneous.",per_arm={a:{"counts":dict(x),"consumed_all_nine_directions":all(x[n]>0 for n in DIRS)}for a,x in counts.items()},per_original=cases)
    (d/"original-nine-direction-input.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["per_arm"]))
if __name__=="__main__":main(Path(sys.argv[1]))
