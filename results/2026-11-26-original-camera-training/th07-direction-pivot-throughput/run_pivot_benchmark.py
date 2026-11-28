"""Run on a released private TH07 KVM host. No rollout is a TRAIN or HELD credit."""
import argparse
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tarfile
import time

from verify_pivot import CAMERA_BYTES, camera_rows, check, compare, digest

ARMS = ("d4","repeat-neutral","d0")
MEMBERS = ("archive.sealed","events.bin","applied.csv","record-stage1.bin","native-input.csv","worker-exit.txt")
GIB = 1024**3
MIB = 1024**2


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


class Monitor:
    def __init__(self, path):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(180)
        self.sock.connect(str(path))
        self.file = self.sock.makefile("rb")
        check("QMP" in json.loads(self.file.readline()),"Wrong monitor")
        self.send("qmp_capabilities")
        check(self.send("query-kvm")=={"enabled":True,"present":True},"KVM unavailable")

    def send(self, cmd, **args):
        self.sock.sendall(json.dumps({"execute":cmd,"arguments":args}).encode()+b"\r\n")
        while True:
            reply=json.loads(self.file.readline())
            if "error" in reply:
                raise RuntimeError(reply["error"])
            if "return" in reply:
                return reply["return"]

    def snapshots(self):
        s=self.send("human-monitor-command", **{"command-line":"info snapshots"})
        return set(re.findall(r"^\s*(?:\d+|--)\s+(\S+)\s+",s,flags=re.M))

    def paused(self):
        return not self.send("query-status")["running"]

    def pause(self):
        if not self.paused():
            self.send("stop")
        check(self.paused(),"QMP did not stop original VM")

    def image(self, op, label):
        check(re.fullmatch(r"th07-[a-z0-9-]+",label) and op in ("savevm","loadvm"),"Invalid snapshot")
        self.pause()
        before=self.snapshots()
        check((label not in before)==(op=="savevm"),"Snapshot collision or missing original")
        report=self.send("human-monitor-command", **{"command-line":f"{op} {label}"})
        check(not report.strip(),f"{op} failed: {report}")
        check(self.snapshots()==(before|{label}) and self.paused(),"Changed snapshot set or runnable VM after image operation")

    def close(self):
        self.file.close()
        self.sock.close()


class Benchmark:
    def __init__(self, args):
        self.source=args.source.resolve()
        self.vm=self.source.parent
        m=re.fullmatch(r"direction-(21769535|21769536)",self.source.name)
        check(m and re.fullmatch(r"/var/tmp/toho-th07-branch(?:-d)?\.[A-Za-z0-9]+",str(self.vm)),
              "Expected an explicitly released private original")
        self.seed=int(m[1])
        check(self.seed==args.release_seed,"Explicit operator release for this seed required")
        port=24409 if self.seed==21769536 else 24407
        check(("-d." in self.vm.name)==(port==24409),"Mismatched private host and source")
        self.base=f"th07-direction-{self.seed}-camera"
        self.pivot_label=f"th07-pivot-bench-{self.seed}"
        check((self.source/"original-branches-closed").is_file(),"Canonical native collection still active")
        self.pivot=json.loads((self.source/"reference-pivot.json").read_bytes())
        self.base_row=json.loads((self.source/"selected.json").read_bytes())
        check(self.pivot["index"]>self.base_row["index"] and self.base_row["tick"]>=128,"No replay prefix at this base")
        roster=json.loads((self.source/"protocol.json").read_bytes())
        check(roster["seed"]==self.seed and roster.get("reference_miss_lookback"),"Wrong original roster")
        self.python=args.python.resolve()
        self.actor=args.actor.resolve()
        check(digest(self.actor.read_bytes())==args.actor_sha256 and b"TH07_BRANCH_REUSE_PIVOT" in self.actor.read_bytes(),
              "Unbound seek-enabled host actor")
        self.case=self.vm/f"pivot-throughput-{self.seed}"
        self.overlay=self.vm/"stage.qcow2"
        check(self.overlay.is_file(),"Missing original private overlay")
        self.start_bytes=self.overlay.stat().st_size
        self.logs=[]
        self.ssh=["ssh","-T","-p",str(port),"-i",str(self.vm/"management-key"),"-o","StrictHostKeyChecking=yes",
                  "-o","BatchMode=yes","-o",f"UserKnownHostsFile={self.vm/'guest-known-hosts'}","ubuntu@127.0.0.1"]
        self.guest_dir=f"/var/tmp/th07-original-branch/native-v6/capture-direction-{self.seed}"
        # The only host-specific difference in this private copy is the guest's loopback SSH port.
        actor_bytes=self.actor.read_bytes()
        check(actor_bytes.count(b'"-p", "24407"')==1,"Unexpected source port")
        self.runnable=actor_bytes.replace(b'"-p", "24407"',f'"-p", "{port}"'.encode())

    def budget(self, provision=0):
        size=self.overlay.stat().st_size
        check(shutil.disk_usage(self.vm).free>=12*GIB+provision and size+provision<=16*GIB
              and size+provision-self.start_bytes<=4*GIB,"Overlay or free-space guard")
        # Symlinks to the pre-existing frozen files consume no study payload budget.
        if self.case.exists():
            used=sum(p.stat().st_size for p in self.case.rglob("*") if not p.is_symlink() and p.is_file())
            check(used <= 256*MIB,"Host artifact budget exceeded")
            return used

    @contextlib.contextmanager
    def timing(self, phase, arm):
        start=time.monotonic()
        ok=False
        try:
            yield
            ok=True
        finally:
            row=dict(phase=phase,arm=arm,seconds=time.monotonic()-start,success=ok)
            self.logs.append(row)
            with (self.case/"timing.jsonl").open("a") as f:
                print(json.dumps(row),file=f)

    def guest(self, code):
        return subprocess.run(self.ssh+["sudo -n sh -ec "+shlex.quote(code)],
                              check=True, capture_output=True,timeout=40).stdout

    def archive(self, folder):
        cmd=(f'cd {self.guest_dir}; for i in $(seq 1 120); do test ! -f worker-exit.txt || break; sleep .1; done; '
             'test "$(cat worker-exit.txt)" = 0; tar -czf - '+' '.join(MEMBERS))
        archive=self.guest(cmd)
        check(len(archive)<=12*MIB,"Oversized native evidence")
        dest=folder/"native"
        dest.mkdir()
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            check({e.name for e in tar.getmembers()}==set(MEMBERS),"Unexpected native evidence set")
            for e in tar.getmembers():
                check(e.isfile() and e.size <= 32*MIB,"Native evidence exceeds cap")
                (dest/e.name).write_bytes(tar.extractfile(e).read())

    def mark_pivot(self, folder):
        payload=self.guest(f"cd {self.guest_dir}; for i in $(seq 1 80); do test ! -f branch-anchor.ready || break; sleep .025; done; cat branch-anchor.ready")
        record=next(csv.DictReader(io.StringIO(payload.decode())))
        dest=json.loads((self.case/"pivot-selected.json").read_bytes())
        for n,k in (("decision","index"),("tick","tick"),("native_word","word"),("spares","spares"),("bombs","bombs"),("camera_ns","camera_ns")):
            check(int(record[n])==dest[k],"Wrong second native pause")
        # The guest transport saves an exact copy of the outstanding unconsumed C packet. The earlier
        # base marker may still exist; validate the actual pending clock and complete pixel digest.
        raw=self.guest(f"cat {self.guest_dir}/selected-camera.bin")
        check(len(raw)==32+CAMERA_BYTES and tuple(struct.unpack("<6IQ",raw[:32]))==
              tuple(dest[k] for k in ("kind","index","tick","word","spares","bombs","camera_ns"))
              and digest(raw[32:])==dest["camera_sha256"],"Guest has a different pending camera")
        (folder/"pivot-native.csv").write_bytes(payload)
        (folder/"pivot-pending-camera.bin").write_bytes(raw)
        rows=camera_rows(folder)
        continue_rows=camera_rows(self.source/"source")
        mapping={r["index"]:r for r in continue_rows}
        check(len(rows)==self.pivot["index"]-self.base_row["index"]+1,"Wrong seek length")
        with (self.source/"source"/"original-gray-hud.bin").open("rb") as f:
            f.seek((self.pivot["index"]-self.base_row["index"]-1)*CAMERA_BYTES)
            check(f.read(112*96)==(self.case/"pivot-prior-gray.bin").read_bytes(),
                  "Wrong previous camera for the frozen policy input")
        check((self.case/"pivot-presample-rng.bin").stat().st_size==(self.source/"presample-rng.bin").stat().st_size,
              "Incomplete pivot RNG")
        for i,r in enumerate(rows):
            other=mapping[r["index"]]
            fields=("index","tick","word","spares","bombs","camera_sha256")
            if i<len(rows)-1:
                fields+=("requested","unmodified_sample")
            check(all(r[k]==other[k] for k in fields),"Seek differed from physical source")

    def collect(self, mode, arm, monitor):
        tag=f"{mode}-{arm}"
        folder=self.case/arm
        self.budget()
        env=dict(os.environ,TH07_BRANCH_START_GATE="1",TH07_BRANCH_REUSE_PIVOT="1" if mode=="pivot" else "0")
        env.setdefault("OMP_NUM_THREADS","1")
        with (self.case/f"{tag}.log").open("xb") as log:
            with self.timing("actor_warmup",tag):
                worker=subprocess.Popen([str(self.python),"-u",str(self.case/"direction_probe.py"),arm],env=env,stdout=log,stderr=log)
                try:
                    limit=time.monotonic()+45
                    while not (folder/"ready").is_file():
                        check(worker.poll() is None and time.monotonic()<limit,"Actor startup failed")
                        time.sleep(.025)
                except BaseException:
                    self.stop_worker(worker)
                    raise
            try:
                with self.timing("snapshot_restore",tag):
                    monitor.image("loadvm",self.pivot_label if mode=="pivot" else self.base)
                with self.timing("resume_and_original",tag):
                    monitor.send("cont")
                    (folder/"start").touch(exist_ok=False)
                    check(worker.wait(timeout=150)==0 and (folder/"closed").is_file(),"Original actor failed")
                if arm=="seek":
                    with self.timing("native_pivot_and_prefix_verification",tag):
                        self.mark_pivot(folder)
                    with self.timing("pivot_save",tag):
                        ram=monitor.send("query-memory-size-summary")
                        reserve=ram["base-memory"]+ram.get("plugged-memory",0)+256*MIB
                        self.budget(reserve)
                        monitor.image("savevm",self.pivot_label)
                    audit={"verified":True,"prefix_decisions":self.pivot["index"]-self.base_row["index"]}
                else:
                    with self.timing("native_archive",tag):
                        self.archive(folder)
                    with self.timing("canonical_verification",tag):
                        audit=compare(folder,self.source/arm,self.pivot)
                        if arm=="repeat-neutral":
                            compare(folder,self.source/"d4",self.pivot)
                audit.update(phase=mode,arm=arm,first_camera_index=camera_rows(folder)[0]["index"])
                self.budget()
                folder.rename(self.case/tag)
                save(self.case/f"{tag}-comparison.json",audit)
                return audit
            finally:
                self.stop_worker(worker)

    @staticmethod
    def stop_worker(proc):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def run(self):
        self.budget()
        with contextlib.closing(Monitor(self.vm/"game-qmp.sock")) as monitor:
            names=monitor.snapshots()
            check(monitor.paused() and self.base in names and self.pivot_label not in names,"Source is not an idle intact base snapshot")
            check(not self.case.exists(),"Bench namespace already exists; preserve any partial result")
            self.case.mkdir(mode=0o700)
            (self.case/"direction_probe.py").write_bytes(self.runnable)
            for name in ("parent.ts","protocol.json","source","selected.json","reference-pivot.json","prior-gray.bin","presample-rng.bin"):
                check((self.source/name).exists(),"Missing canonical "+name)
                (self.case/name).symlink_to(self.source/name)
            if (self.source/"risk.ts").is_file():
                (self.case/"risk.ts").symlink_to(self.source/"risk.ts")
            audit=[]
            try:
                with self.timing("preflight","all"):
                    canonical={a:compare(self.source/a,self.source/a,self.pivot) for a in ARMS}
                    compare(self.source/"repeat-neutral",self.source/"d4",self.pivot)
                    raw_sha={}
                    for arm in (*ARMS,"source"):
                        archive=self.source/(arm+"-evidence.tar.gz")
                        raw_sha[arm]=digest(archive.read_bytes())
                        with tarfile.open(archive) as tar:
                            for member in ("decisions.ndjson","original-gray-hud.bin",*("native/"+n for n in MEMBERS)):
                                relative=arm+"/"+member
                                check(digest(tar.extractfile(relative).read())==digest((self.source/relative).read_bytes()),
                                      "Canonical source and sealed original archive disagree: "+relative)
                    receipt=self.source/"verified-release.json"
                    if receipt.is_file():
                        expected=json.loads(receipt.read_bytes())["raw_sha256"]
                        check(all(expected[k+"-evidence.tar.gz"]==v for k,v in raw_sha.items()),"Release digest differs")
                    save(self.case/"registration.json",dict(seed=self.seed,role="engineering",training_rows=0,held_rows=0,
                         arms=ARMS,base=self.base,pivot=self.pivot_label,source_arms=canonical,
                         index=self.pivot["index"],native_tick=self.pivot["tick"],source_protocol_sha256=digest((self.source/"protocol.json").read_bytes()),
                         actor_sha256=digest(self.actor.read_bytes()),deployed_sha256=digest(self.runnable),source_archives=raw_sha,
                         host_python=str(self.python),base_selected_sha256=digest((self.source/"selected.json").read_bytes()),
                         pivot_source_sha256=digest((self.source/"reference-pivot.json").read_bytes()),snapshots_before=sorted(names),
                         storage={"max_overlay_growth_bytes":4*GIB,"max_overlay_file_bytes":16*GIB,"max_host_artifacts_bytes":256*MIB},
                         order=["base-d4","base-repeat-neutral","base-d0","setup-seek","pivot-d4","pivot-repeat-neutral","pivot-d0"]))
                for arm in ARMS:
                    audit.append(self.collect("base",arm,monitor))
                audit.append(self.collect("setup","seek",monitor))
                for arm in ARMS:
                    audit.append(self.collect("pivot",arm,monitor))
                check(monitor.snapshots()==names|{self.pivot_label},"Unexpected snapshot set")
                with self.timing("restore_original_base_paused","cleanup"):
                    monitor.image("loadvm",self.base)
                save(self.case/"verified.json",dict(verified=True,training_rows=0,held_rows=0,original_vm_paused=True,
                     base_preserved=True,secondary_snapshot_retained=self.pivot_label,
                     overlay_growth_bytes=self.overlay.stat().st_size-self.start_bytes,host_bytes=self.budget(),
                     comparisons=audit,timing=self.logs,economics=economics(self.logs,audit)))
            finally:
                monitor.pause()


def economics(logs, audit):
    def seconds(mode, phases=None):
        return sum(r["seconds"] for r in logs if r["arm"].startswith(mode+"-") and
                   (phases is None or r["phase"] in phases))
    n=len(ARMS)
    b,p,setup=(seconds(m) for m in ("base","pivot","setup"))
    canonical_count=sum(r["suffix_decisions"] for r in audit if r["phase"]=="base")
    prefix=next(r["prefix_decisions"] for r in audit if r["phase"]=="setup")
    check(canonical_count==sum(r["suffix_decisions"] for r in audit if r["phase"]=="pivot"),
          "Different actual follow-up game work")
    return dict(canonical_suffix_decisions_per_method=canonical_count,base_replayed_prefix_decisions=n*prefix,
                pivot_one_time_prefix_decisions=prefix,base_wall_seconds=b,pivot_warm_wall_seconds=p,
                pivot_setup_seconds=setup,pivot_setup_inclusive_seconds=p+setup,
                observed_setup_inclusive_speedup=b/(p+setup),observed_after_setup_speedup=b/p,
                extrapolated_break_even_branches=(setup/((b-p)/n) if b>p else None),
                baseline_followup_decisions_per_total_second=canonical_count/b,
                pivot_followup_decisions_per_setup_inclusive_second=canonical_count/(p+setup),
                observed_total_chosen_branches_per_method=n,
                note="Three fixed arms, one host/anchor, base first. Extrapolation assumes the same per-branch time difference.")


if __name__=="__main__":
    import fcntl
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--python",type=Path,required=True,help="Qualified host CPU PyTorch interpreter")
    p.add_argument("--actor",type=Path,required=True,help="The bound seek-capable direction_probe.py")
    p.add_argument("--actor-sha256",required=True)
    p.add_argument("--release-seed",required=True,type=int)
    args=p.parse_args()
    b=Benchmark(args)
    # Lock the immutable existing base directory inode without writing to the original source directory.
    fd=os.open(b.source,os.O_RDONLY|os.O_DIRECTORY)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        b.run()
    finally:
        os.close(fd)
