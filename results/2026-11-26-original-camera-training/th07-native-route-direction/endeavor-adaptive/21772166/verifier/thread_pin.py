"""Qualify singleton vCPU and emulator affinities inside the one prospectively owned QEMU scope."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from check_guest import qmp,g

ROOT=Path(__file__).resolve().parent
BOUND={0:9,1:15}
IO=3
POLICY=7
def require(value,msg):
    if not value:
        raise RuntimeError(msg)
def cores():
    res={}
    for c in (IO,POLICY,*BOUND.values()):
        p=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
        res[c]=[int((p/'physical_package_id').read_text()),int((p/'core_id').read_text()),(p/'thread_siblings_list').read_text().strip()]
    require(len(set(tuple(v[:2]) for v in res.values()))==4,'physical CPU cores overlap')
    return res
def cpu_sample():
    fields=lambda:{int(a[0][3:]):[sum(map(int,a[1:9])),int(a[4])+int(a[5])] for a in (s.split() for s in Path('/proc/stat').read_text().splitlines()) if a[0][3:].isdigit() and a[0].startswith('cpu')}
    a=fields();time.sleep(4);b=fields()
    return {i:round(1-(b[i][1]-a[i][1])/(b[i][0]-a[i][0]),3) for i in (3,7,9,15,19,23,25,31)}
def taskstat(task):
    s=(task/'stat').read_text();values=s[s.rindex(')')+2:].split()
    return int(values[11])+int(values[12])
def main():
    require(Path.cwd()==ROOT and re.fullmatch(r'/var/tmp/toho-th07-tmp-e\.[A-Za-z0-9]{8}',str(ROOT)),'unowned scope')
    name='moonbow-th07-tmp-e-'+ROOT.name.rsplit('.',1)[1]
    require((ROOT/'container-name.txt').read_text().strip()==name,'container identity')
    container=json.loads(subprocess.check_output(['docker','inspect',name]))[0]
    require(container['State']['Running'] and container['HostConfig']['CpusetCpus']=='3,9,15' and container['HostConfig']['NanoCpus']==2_000_000_000,'scoped container CPU contract')
    pid=int(container['State']['Pid']);line=(Path('/proc')/str(pid)/'cgroup').read_text().strip().split('::',1)[1]
    cg=Path('/sys/fs/cgroup')/line.lstrip('/');members=[int(l) for l in (cg/'cgroup.procs').read_text().splitlines()]
    q,=[p for p in members if (Path('/proc')/str(p)/'comm').read_text().startswith('qemu-system')]
    proc=Path('/proc')/str(q);cmd=(proc/'cmdline').read_bytes()
    require(b'/case/game-qmp.sock' in cmd and b'/mutable/stage.qcow2' in cmd and proc.stat().st_uid==os.geteuid(),'process owner or argv mismatch')
    vcpu=qmp('query-cpus-fast');nsmap={int(a['thread-id']):int(a['cpu-index']) for a in vcpu}
    require(len(nsmap)==2 and set(nsmap.values())==set(BOUND),'missing QMP vCPU identity')
    def snapshot(assign):
        rows=[];seen=set()
        tasks=sorted((proc/'task').iterdir(),key=lambda t:t.name!=str(q))
        for task in tasks:
            handle=int(task.name);status=(task/'status').read_text();inside=int(re.search(r'^NSpid:\s*(.+)$',status,re.M)[1].split()[-1])
            require(int(re.search(r'^Tgid:\s*(\d+)',status,re.M)[1])==q and (task/'cgroup').read_text().strip().endswith(line),'unowned process thread')
            num=nsmap.get(inside);target=BOUND[num] if num is not None else IO
            if num is not None:seen.add(num)
            prev=sorted(os.sched_getaffinity(handle))
            if assign:os.sched_setaffinity(handle,{target})
            after=sorted(os.sched_getaffinity(handle))
            require(after==[target],'thread failed singleton CPU binding')
            rows.append(dict(host_tid=handle,guest_container_tid=inside,thread=(task/'comm').read_text().strip(),
                             vcpu_index=num,mask_before=prev,effective_mask=after,task_cpu_ticks=taskstat(task)))
        require(seen==set(BOUND),'thread namespace mapping failed')
        return rows
    topology=cores();utilization=cpu_sample()
    require(all(utilization[i] < .70 for i in (3,7,9,15)),'allocated logical CPU headroom below 30%')
    assigned=snapshot(True);snapshot(False)
    require('empty' in g("! pgrep -x th07.exe >/dev/null && echo empty"),'preexisting game in fresh scope')
    test="""import os,signal,time
p=os.fork()
if p==0:
 os.kill(os.getpid(),signal.SIGSTOP)
 goal=time.thread_time()+0.6
 while time.thread_time()<goal:pass
 os._exit(0)
_,st=os.waitpid(p,os.WUNTRACED)
assert os.WIFSTOPPED(st)
state=next(x for x in open(f'/proc/{p}/status') if x.startswith('State:'))
assert 'T' in state
os.kill(p,signal.SIGCONT);_,exitcode=os.waitpid(p,0);assert exitcode==0
print('verified T then resumed; 0.6 guest CPU seconds')"""
    samples=[]
    for chosen in BOUND:
        before={r['vcpu_index']:r['task_cpu_ticks'] for r in snapshot(False) if r['vcpu_index'] is not None}
        result=g('taskset -c '+str(chosen)+' python3 -c '+shlex.quote(test))
        after={r['vcpu_index']:r['task_cpu_ticks'] for r in snapshot(False) if r['vcpu_index'] is not None}
        delta={k:after[k]-before[k] for k in BOUND}
        require('verified T' in result and delta[chosen]>=35,'guest CPU activity did not map to reported singleton vCPU')
        samples.append(dict(guest_task_affinity=chosen,original_game_process_count=0,verified_stopped_then_resumed=True,owned_vcpu_scheduler_ticks=delta))
    return dict(scope_token=ROOT.name,container=name,container_id=container['Id'],owned_qemu_host_pid=q,qmp_cpus=vcpu,host_cpu_topology=topology,host_busy_fraction_sample_4s=utilization,
                raw_initial_thread_bindings=assigned,final_thread_bindings=snapshot(False),controlled_guest_activity=samples,clock_ticks_per_second=os.sysconf('SC_CLK_TCK'),
                guest_policy='original SCHED_OTHER nice values retained',scope_only=True)
if __name__=='__main__':print(json.dumps(main()))
