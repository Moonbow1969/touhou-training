"""Enroll all and only the previously admitted original AI TRAIN sources."""
from pathlib import Path
import hashlib,json,sys
D=Path('outputs/touhou-vision-261126');OLD=D/'th07-two-host-rgb96-train';HUM=D/'th07-dual-resolution-human-train';S=D/'th07-ai-human-replay-domain';W=Path(__file__).parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def write(p,j):
    with p.open("x",encoding="utf8",newline="\n") as f:json.dump(j,f,indent=2);f.write("\n")
def run():
    v=read(OLD/'acquisition.json');h=read(HUM/'protocol.json');proto=read(OLD/'protocol.json');parent=v['behavior_sha256']
    assert parent=='a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e'
    assert sha(OLD/'protocol.json')==v['native_protocol_sha256'] and (h['rank'],h['shot'],h['native_stage'])==('Normal','Reimu A',1)
    files=['sensor','retail_gray_sensor.c','archive.h','native_input.c','snapshot_exact.h','start.sh','title-ref.png','physical.py']
    seeds=[r['seed'] for r in v['sources'] if r['eligible']];assert seeds==[21771251,21771252,21771253,21771351,21771352,21771353,21771354]
    queues={'accelerator':[21771251,21771252,21771352,21771354],'endeavor':[21771351,21771253,21771353]}
    assert sorted(sum(queues.values(),[]))==seeds
    sys.path[:0]=['work/th14-rl/tools/rollout-worker-probe/th07-retail100b','work/th14-rl/replays']
    from seal import source_info
    rows=[]
    for k in seeds:
        r,=[r for r in v['sources'] if r['seed']==k];src=OLD/'raw'/f'{k}-parent';tr=read(src/'source-transfer.json')
        assert r['role']=='train' and r['actor_sha256']==parent and r['original_native_gate_passed'] and r['color_source_checked'] and not r['stage2']
        assert sha(src/'source-transfer.json')==r['source_sha256'] and tr['seed']==k
        files_sha={n:sha(src/n) for n in ['official-policy.rpy','native-input.csv','record-stage1.bin','verified.json','policy-trace.npz']}
        for n,b in files_sha.items():assert tr['member_sha256'][n]==b
        words=source_info(src/'official-policy.rpy',1)[0];t=r['native_final_stage1_tick']
        assert abs(len(words)-t)<=12 and read(src/'verified.json')['passed']
        rows.append(dict(seed=k,original_host=r['host'],role='train',arm='parent',policy_sha256=parent,source_transfer_sha256=r['source_sha256'],source_sha256=files_sha,terminal_tick=t,replay_word_count=len(words),replay_words_sha256=hashlib.sha256(words.tobytes()).hexdigest()))
    S.mkdir(exist_ok=False)
    write(S/'protocol.json',dict(role='train',purpose='Same-render original AI replay camera, aligned to the eight registered authentic human TRAIN subjects. No policy is run during replay and no optimizer runs here.',executable_sha256=h['executable_sha256'],data_sha256=h['data_sha256'],acquisition_sha256=sha(OLD/'acquisition.json'),original_training_protocol_sha256=sha(OLD/'protocol.json'),human_protocol_sha256=sha(HUM/'protocol.json'),human_observer_source_sha256=h['observer_source_sha256'],human_archive_source_sha256=h['writer_source_sha256'],low_camera='Human replay camera ABI: X root 640x480 BGRA, test same replay stage/cursor/current/previous and native clock divisible by four before and after read, crop x32..415,y16..463; integer Rec601 luma and exact 4x4 staged rounded box to 96x112. No 192x224 stream. Sparse first/64/256/every512 crops independently validate all low-res bytes against PIL.',admission='TRAIN-only current/previous words checked against signed replay at t-1/t-2. Rank, shot zero continues, native stocks/score must directly match original at the same t for each eligible row; score/timing disagreements stay explicitly unknown. Record exact t-4 predecessor, signed original next four keys, and human-equivalent movement/focus/shoot/any next four X onset. No post-start repetition, no same-seed replacement.',cpu={'accelerator':[10,12,14],'endeavor':[1,3,5]},queues=queues,excluded_originals=[dict(seed=21771254,reason='Previously failed original qualification; never played here.')],sources=rows,collector_sha256={n:sha(W/n) for n in files}))
    print('FROZEN',sha(S/'protocol.json'),flush=True)
if __name__=='__main__':run()

