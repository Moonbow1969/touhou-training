#!/bin/bash
set -euo pipefail
umask 077
r=$(dirname "$PWD")
[[ "$r" =~ ^/var/tmp/toho-th07-branch-f5\.[[:alnum:]]{8}$ && "${PWD##*/}" == focus ]]
opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$r/guest-known-hosts" -i "$r/management-key")
g=(ssh -T -p 24432 "${opts[@]}" ubuntu@127.0.0.1)
sc=(scp -q -P 24432 "${opts[@]}")
v=/var/tmp/th07-original-branch/native-v6
cap=$v/capture-direction-21772075
py=$HOME/.local/share/toho-ml/distributed-ppo/venv/bin/python
export PYTHONPATH=$HOME/.local/share/toho-ml/distributed-ppo/venv/lib/python3.14/site-packages:/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
trap 'python3 qmp.py "$r" pause >> final-qmp.jsonl 2>&1 || true' EXIT
test "$(sha256sum parent.ts|cut -d" " -f1)" = a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e
test "$(sha256sum registration.json|cut -d" " -f1)" = 2edec779b8fc07d1b484263bc9f901a73ef5f0abeb3249e795fcb85c1926aa9c
"${sc[@]}" guest_21770511.py ubuntu@127.0.0.1:/tmp/focus-guest.py
"${sc[@]}" relay.py ubuntu@127.0.0.1:/tmp/focus-relay.py
"${sc[@]}" original-actor ubuntu@127.0.0.1:/tmp/focus-actor
"${g[@]}" "sudo -n bash -ec 'p=\$(pgrep -x th07.exe); test \$(readlink /proc/\$p/root) = $v/wine; taskset -apc 0 \$p >/tmp/focus-cpu; test ! -e $cap; mkdir -m700 $cap; mount --bind $cap $v/wine/capture; install -m755 /tmp/focus-actor $v/wine/direction-probe-21772075; chroot $v/wine /lib64/ld-linux-x86-64.so.2 --list /direction-probe-21772075 >$cap/preflight-loader.txt; nohup taskset -c 1 python3 -u /tmp/focus-guest.py >$cap/guest.log 2>&1 </dev/null & echo \$! >$cap/guest.pid'"
waitmark(){ "${g[@]}" "sudo -n bash -ec 'for i in \$(seq 1 120); do test ! -e $cap/$1 || exit 0; sleep .05; done; exit 1'"; }
snapshot_raw(){ "${g[@]}" "sudo -n sh -ec 'cd $cap; tar czf - --exclude=policy.sock .'" >"$1/raw.tgz"; }
watch(){ taskset -c 26 "$py" -u policy.py "$1" >"$1-policy.log" 2>&1 & worker=$!; for i in $(seq 1 400); do test ! -e "$1/ready" || return 0; kill -0 "$worker"; sleep .075; done; return 1; }
waitmark transport-ready
watch prefix; touch prefix/start; waitmark prefix-client-attached
"${g[@]}" "sudo -n chroot $v/wine env DISPLAY=:73 sh -ec 'xdotool keyup Left Right Up Down Shift_L z x; xdotool keydown z; sleep .08; xdotool keyup z'"
date -u +%s.%N >original-start-utc
if ! wait "$worker"; then snapshot_raw prefix; echo prefix-excluded >disposition; exit 0; fi
if ! test -s pivot.json; then waitmark worker-exit.txt || true; snapshot_raw prefix; echo no-anchor-real-endpoint >disposition; date -u +%s.%N >completed; exit 0; fi
waitmark ready-for-snapshot; waitmark branch-anchor.ready
python3 qmp.py "$r" save >saved.jsonl
for arm in $(python3 -c 'import json;print(*json.load(open("registration.json"))["branch_order"])'); do
    watch "$arm"
    python3 qmp.py "$r" restore >"$arm/restore.jsonl"
    python3 qmp.py "$r" resume >"$arm/resume.jsonl"
    touch "$arm/start"
    if wait "$worker"; then echo host-completed >"$arm/disposition"; else echo host-technically-excluded >"$arm/disposition"; fi
    waitmark worker-exit.txt || true
    snapshot_raw "$arm"
    echo "$arm" >>physical-arms
done
date -u +%s.%N >completed
