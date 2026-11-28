from prepare import w,out,repo,reg,remote,host,dump
import re,sys,hashlib,subprocess,time,tarfile,io,json
def sha(b):return hashlib.sha256(b).hexdigest()
def run():
    casefile=w/"vm.private.txt";assert not casefile.exists(),"reserved original already provisioned"
    refs=(w.parent/"ordinary-focus-21772075"/"vm.private.txt").read_text().strip()
    assert re.fullmatch(r"/var/tmp/toho-th07-branch-f5\.[A-Za-z0-9]{8}",refs)
    # All media are reused read-only. Preflight compiled source before any menu input.
    names=["native_input.c","archive.h","phase_wire.h","passive_fields.h","resource_view.h","stock_gate.py","guest_21770511.py","relay.py","qmp.py","policy.py","run.sh","record_actor.c","reforward.py"]
    dump(out/"execution-binding.json",dict(policy=reg["pure_visual_parent_sha256"],names={n:sha((w/n).read_bytes()) for n in names}))
    c=remote("umask 077; test $(awk '/MemAvailable:/{print $2}' /proc/meminfo) -gt 7340032 && mktemp -d /var/tmp/toho-th07-branch-m1.XXXXXXXX").decode().strip()
    assert re.fullmatch(r"/var/tmp/toho-th07-branch-m1\.[A-Za-z0-9]{8}",c);casefile.write_text(c)
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w:gz") as t:
        for n in names:t.add(w/n,arcname=n)
        for n in ("registration.json","execution-binding.json"):t.add(out/n,arcname=n)
    remote("set -eu; umask 077; cd "+c+"; mkdir focus; cd focus; tar xzf -; cc -O2 -pthread record_actor.c -ldl -lm -o original-actor; bash -n run.sh; ln "+refs+"/focus/parent.ts .; sha256sum original-actor parent.ts >binaries.sha256",buf.getvalue())
    remote("cd "+c+" && for f in noble-server-cloudimg-amd64.img native-v6.fs th07.iso immutable-media.sha256; do ln "+refs+"/\"$f\" \"$f\" || exit 2; done && cat >start.sh && chmod 700 start.sh && ./start.sh",(w/"start.sh").read_bytes())
    subprocess.run([sys.executable,"-u",str(w/"menu_go.py")],check=True)
    pid=remote("set -eu; cd "+c+"/focus; cat >engineering-menu.json; nohup bash run.sh >controller.log 2>&1 </dev/null & echo $! >controller.pid; cat controller.pid",(out/"engineering-menu.json").read_bytes()).decode().strip()
    dump(out/"dispatch.json",dict(seed=reg["seed"],physical_controller_pid=int(pid),menu_sha256=sha((out/"engineering-menu.json").read_bytes())))
    print("ORDINARY ORIGINAL",pid,flush=True)
    for _ in range(220):
        if remote("cd "+c+"/focus; test ! -e final-qmp.jsonl || echo end").strip():break
        time.sleep(2)
    else:raise TimeoutError("bounded original has not sealed")
    if remote("cd "+c+"/focus; test ! -s pivot.json || echo yes").strip()==b"yes":
        subprocess.run([sys.executable,"-u",str(w/"collect.py")],check=True)
    else:
        data=remote("cd "+c+"/focus; tar czf - prefix prefix-policy.log controller.log final-qmp.jsonl original-start-utc disposition")
        (out/"no-anchor-source.tgz").write_bytes(data)
        print("No qualified predeclared anchor",sha(data),flush=True)
if __name__=="__main__":run()
