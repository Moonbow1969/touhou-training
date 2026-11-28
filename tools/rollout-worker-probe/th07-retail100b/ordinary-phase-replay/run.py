"""Enroll only two previously signed ordinary replay files into a separate read-only diagnostic."""
from pathlib import Path
import sys,hashlib,json,subprocess,shlex,time,tarfile
sys.path.insert(0,'work/th07-route-engineering')
from stage_movement_pairs import host_connection,remote,stage_file
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent;D=ROOT/'outputs/touhou-vision-261126';BASE=D/'th07-ordinary-letty-phase-replay'
HOST='accelerator'
ROSTER={21770821:('th07-contact-ppo-next-train','parent','train',8714),21770831:('th07-contact-ppo-confirmation','contact','held',8869)}
def sha(p):
 with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def load(p):return json.loads(p.read_bytes())
def save(p,v):
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,indent=2,sort_keys=True);f.write('\n')
def start(seed):
 study,arm,role,t=ROSTER[seed];c=D/study/'raw'/f'{seed}-{arm}';s=BASE/str(seed)
 proto=load(D/study/'protocol.json');row,=[r for r in proto['lanes'] if (r['seed'],r['arm'])==(seed,arm)]
 assert row['role']==role and row['native_rank']==1
 tr=load(c/'source-transfer.json');assert tr['protocol_sha256']==sha(D/study/'protocol.json')
 for n,h in tr['member_sha256'].items():assert sha(c/n)==h
 v=load(c/'verified.json');assert v['terminal_observed_tick']==t and v['outcome']=='game-over' and v['terminal_continues']==0 and v['passed'] and v['sha256']==row['sha256']
 side={}
 if (c/'contact-observer/sidecar-transfer.json').exists():
  side=load(c/'contact-observer/sidecar-transfer.json')
  for n,h in side.items():assert sha(c/'contact-observer'/n)==h
 ecl=ROOT/'work/th07-retail-census/practice-accel/full-horizon-v2/spell-monitor.c';adapter=ROOT/'work/th14-rl/scripts/th07_direction_phase_adapter.py'
 exact=ROOT/'work/th07-dual-human-train-261128/tools';files={n:HERE/n for n in ('phase-reader','phase-reader.c','snapshot_exact.h','passive_onset.c')};files.update({n:exact/n for n in ['title-ref.png','start.sh']})
 image='sha256:e9bb0cd2e582e8b6f841aff4c37f801c83e367cd3457d012f6c69aef0139a475'
 assets=proto['host_asset_sha256'][HOST]
 if seed==21770831:
  first=load(BASE/'21770821/phase-verification.json')
  assert first['scoped_phase_and_loss_event_proof']['exact'] and first['terminal_or_last_playable_matched']
 root=remote(HOST,"umask 077 && mktemp -d /var/tmp/moonbow-th07-retail-100b-preflight/phase-replay.XXXXXXXX")
 assert root.startswith('/var/tmp/moonbow-th07-retail-100b-preflight/phase-replay.')
 s.mkdir(parents=True,exist_ok=False)
 reg=dict(source_id=seed,source_study=study,source_arm=arm,source_role=role,measurement_role='outcome diagnostic',optimizer_rows=0,host=HOST,cpus=[10,12,14],terminal=t,image=image,
  source_actor_sha256=row['sha256'],original_sha256={n:sha(c/n) for n in ['official-policy.rpy','native-input.csv','record-stage1.bin','verified.json','source-transfer.json','policy-trace.npz']},phase_mapping_sha256=sha(adapter),historical_phase_sensor_sha256=sha(ecl),source_sidecar=side,source_protocol_sha256=tr['protocol_sha256'],files={n:sha(f) for n,f in files.items()},controller_sha256=sha(HERE/'physical.py'),exe_sha256=assets['input/th07.exe'],dat_sha256=assets['input/th07.dat'],replay_sha256=sha(c/'official-policy.rpy'),method='Actual Stage 1 playback. Accept only double-read identical native phase within identical replay state. Original previous/current apply at replay t−1; body, health, score and resources at same t. Verify signatures before phase, without assuming all display pixels agree. Use only verified Sub38, ID3, Sub39 and ID7. Held original used solely for outcome diagnosis. Original contact and committed miss are separate events.')
 save(s/'registration.json',reg);(s/'scope.private.txt').write_text(root)
 remote(HOST,f"set -eu; cd '{root}'; mkdir tools raw; ln -s /var/tmp/moonbow-th07-retail-100b-preflight/common-normal/input input")
 for n,p in files.items():stage_file(HOST,p,root+'/tools/'+n)
 for n,p in [('physical.py',HERE/'physical.py'),('registration.json',s/'registration.json'),('raw/th7_01.rpy',c/'official-policy.rpy')]:stage_file(HOST,p,root+'/'+n)
 hashes={**{'tools/'+n:h for n,h in reg['files'].items()},'input/th07.exe':reg['exe_sha256'],'input/th07.dat':reg['dat_sha256'],'raw/th7_01.rpy':reg['replay_sha256'],'physical.py':reg['controller_sha256'],'registration.json':sha(s/'registration.json')}
 command='; '.join(f'test "$(sha256sum {n}|cut -d" " -f1)" = "{h}"' for n,h in hashes.items());_,_,py=host_connection(HOST)
 print(seed,sha(s/'registration.json'),remote(HOST,f"""set -eu; cd '{root}'; {command}; chmod 755 tools/phase-reader; docker run --rm --network none --cpuset-cpus 10,12,14 -v '{root}/tools:/tool:ro' --entrypoint sh {image} -c 'ldd /tool/phase-reader >/tmp/link 2>&1; if grep -q "not found" /tmp/link; then exit 41; fi; /tool/phase-reader; test $? -eq 2'; nohup {py} -u physical.py >physical.log 2>&1 </dev/null & echo $! >controller.pid; cat controller.pid"""),flush=True)
def collect(seed):
 s=BASE/str(seed);root=(s/'scope.private.txt').read_text();deadline=time.monotonic()+350
 while time.monotonic()<deadline:
  state=remote(HOST,f"cd '{root}'; if kill -0 $(cat controller.pid) 2>/dev/null && ! grep -q '^State:.*Z' /proc/$(cat controller.pid)/status; then echo RUN; else echo DONE; fi")
  if state=='DONE':break
  time.sleep(4)
 else:raise TimeoutError('bounded playback controller')
 hs=remote(HOST,f"cd '{root}/raw'; find . -maxdepth 2 -type f ! -name th7_01.rpy ! -name game.log -exec sha256sum {{}} +").splitlines()
 hashes={n.removeprefix('./'):h for h,n in (r.split() for r in hs)}
 assert hashes and all('..' not in n and not n.startswith('/') for n in hashes)
 options,ep,_=host_connection(HOST);p=s/'phase-source.tar.gz'
 with p.open('xb') as f:subprocess.run(['ssh',*options,ep,f"cd '{root}/raw'; tar -czf - -- "+' '.join(shlex.quote(n) for n in hashes)],stdout=f,check=True,timeout=90)
 with tarfile.open(p,'r|gz') as z:got={m.name:hashlib.file_digest(z.extractfile(m),'sha256').hexdigest() for m in z if m.isfile()}
 assert got==hashes;save(s/'source-custody.json',dict(sha256=sha(p),members=got,registration_sha256=sha(s/'registration.json')))
 print(remote(HOST,f"cd '{root}'; tail -2 physical.log; cd raw/replay; cat reader.exit reader.log"),flush=True)
if __name__=='__main__':{'launch':start,'collect':collect}[sys.argv[1]](int(sys.argv[2]))
