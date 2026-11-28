"""Bind an isolated copy of the qualified original packet actor to the three-input visual policy."""
from pathlib import Path
import hashlib

SOURCES={"accelerator":"679c68e46ce33ac89e91721684536e5b3544fc17790eac54f787ab3f3270bb61","endeavor":"2e1a31cb44f6fc29b399bd7b8a0f9cfb450e1f19ab2468c8d217273200a3892b"}
def build(host,source,destination):
    assert hashlib.sha256(source.read_bytes()).hexdigest()==SOURCES[host]
    s=source.read_text(encoding="utf8")
    start=s.index('uses_previous_movement = ')
    end=s.index("assert plan['budget_ms']",start)
    s=s[:start]+"""from visual_history import VisualHistory
cache=VisualHistory(model)
history_rows=[];history_delta=[];history_tokens=[]
with torch.inference_mode():
    for _ in range(4):
        result=model(torch.zeros(1,2,112,96),torch.zeros(1,3,128),torch.zeros(1,3,dtype=torch.bool))
        assert [tuple(v.shape) for v in result]==[(1,9),(1,2),(1,2),(1,2),(1,1),(1,128)]
"""+s[end:]
    a=s.index('            obs=torch.stack');b=s.index('            action=[',a)
    s=s[:a]+"""            heads,history_indices,delta_index=cache.forward(i,tick,x)
"""+s[b:]
    s=s.replace('            previous_movement.fill_(move)\n','')
    a=s.index('            prev=x')
    s=s[:a]+s[a:].replace('            prev=x','            history_rows.append(history_indices);history_delta.append(delta_index);history_tokens.append(heads[5][0].numpy().copy())',1)
    s=s.replace("logp=np.asarray(logs),value=np.asarray(values),native_tick=np.asarray(ticks),camera_ns=np.asarray(times))","logp=np.asarray(logs),value=np.asarray(values),native_tick=np.asarray(ticks),camera_ns=np.asarray(times),\n                        history_input_rows=np.asarray(history_rows,dtype=np.int32).reshape(-1,3),difference_input_row=np.asarray(history_delta,dtype=np.int32),\n                        returned_visual_tokens=np.asarray(history_tokens,dtype=np.float32).reshape(-1,128))")
    assert 'history_input_rows=' in s and 'previous_movement' not in s
    compile(s,str(destination),"exec")
    destination.write_text(s,encoding="utf8",newline="\n")

