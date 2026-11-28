"""Record stock at original miss commits only across two observed consecutive native states."""
import io,json,tarfile
from pathlib import Path
import numpy as np
def read(path):
    with tarfile.open(path) as z:
        raw=z.extractfile("prefix/raw.tgz")
        with tarfile.open(fileobj=io.BytesIO(raw.read())) as b:
            files={x.name.removeprefix("./"):x for x in b.getmembers()}
            get=lambda k:b.extractfile(files[k]).read()
            tape=np.frombuffer(get("record-stage1.bin")[44:],"<u2").reshape(-1,2)
            phase=np.frombuffer(get("phase-native.bin"),"<i4").reshape(-1,25)
            commits=np.flatnonzero((tape[:,1]&4)!=0)
            return [dict(tick=int(t),previous_spares=int(phase[t-1,5]),previous_bombs=int(phase[t-1,6]),previous_player_state=int(phase[t-1,9]),
                       same_tick_spares=int(phase[t,5]),same_tick_bombs=int(phase[t,6]),observed_native_miss=int(phase[t,7]),
                       direct_two_tick_verified=bool(np.all(phase[t-1:t+1,23]==1) and np.all(phase[t-1:t+1,24]==0) and phase[t-1,0]==t-1 and phase[t,0]==t),event_bits=int(tape[t,1]))
                       for t in commits]
if __name__=="__main__":
    import sys
    case=Path(sys.argv[1])
    events=read(case/"no-anchor-source.tgz")
    (case/"at-miss-stocks.json").write_text(json.dumps(events,indent=2)+"\n")
    print([(e["tick"],e["previous_bombs"],e["direct_two_tick_verified"]) for e in events])
