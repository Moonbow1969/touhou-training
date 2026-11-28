#!/bin/bash
set -euo pipefail
umask 077
r=$(dirname "$PWD")
[[ "$r" =~ ^/var/tmp/toho-th07-branch-wh1\.[[:alnum:]]{8}$ && "${PWD##*/}" == focus ]]
opts=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$r/guest-known-hosts" -i "$r/management-key")
g=(ssh -T -p 24460 "${opts[@]}" ubuntu@127.0.0.1)
sc=(scp -q -P 24460 "${opts[@]}")
v=/var/tmp/th07-original-branch/native-v6
cap=$v/capture-direction-21772181
py=$HOME/.local/share/toho-ml/distributed-ppo/venv/bin/python
export PYTHONPATH=$HOME/.local/share/toho-ml/distributed-ppo/venv/lib/python3.14/site-packages:/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
trap 'python3 qmp.py "$r" pause >> final-qmp.jsonl 2>&1 || true' EXIT
test "$(sha256sum parent.ts|cut -d" " -f1)" = a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e
test "$(sha256sum registration.json|cut -d" " -f1)" = a5cdf0913084a2079d8a958e5331a4b786bbc62f12f4cfd7210b73e82d4043eb
"${sc[@]}" guest_21770511.py ubuntu@127.0.0.1:/tmp/focus-guest.py
"${sc[@]}" relay.py ubuntu@127.0.0.1:/tmp/focus-relay.py
"${sc[@]}" original-actor ubuntu@127.0.0.1:/tmp/focus-actor
"${g[@]}" "sudo -n bash -ec 'p=\$(pgrep -x th07.exe); test \$(readlink /proc/\$p/root) = $v/wine; taskset -apc 0 \$p >/tmp/focus-cpu; test ! -e $cap; mkdir -m700 $cap; mount --bind $cap $v/wine/capture; install -m755 /tmp/focus-actor $v/wine/direction-probe-21772181; chroot $v/wine /lib64/ld-linux-x86-64.so.2 --list /direction-probe-21772181 >$cap/preflight-loader.txt; nohup taskset -c 1 python3 -u /tmp/focus-guest.py >$cap/guest.log 2>&1 </dev/null & echo \$! >$cap/guest.pid'"
waitmark(){ "${g[@]}" "sudo -n bash -ec 'for i in \$(seq 1 120); do test ! -e $cap/$1 || exit 0; sleep .05; done; exit 1'"; }
snapshot_raw(){ "${g[@]}" "sudo -n sh -ec 'cd $cap; tar czf - --exclude=policy.sock .'" >"$1/raw.tgz"; }
watch(){ taskset -c 26 "$py" -u policy.py "$1" >"$1-policy.log" 2>&1 & worker=$!; for i in $(seq 1 400); do test ! -e "$1/ready" || return 0; kill -0 "$worker"; sleep .075; done; return 1; }
waitmark transport-ready
watch origin; touch origin/start; waitmark prefix-client-attached
"${g[@]}" "sudo -n chroot $v/wine env DISPLAY=:73 sh -ec 'xdotool keyup Left Right Up Down Shift_L z x; xdotool keydown z; sleep .08; xdotool keyup z'"
date -u +%s.%N >original-start-utc
finish_early() {
    printf '%s\n' "$2" > disposition
    waitmark worker-exit.txt || true
    snapshot_raw "$1" || true
    date -u +%s.%N >completed
    exit 0
}
if ! wait "$worker" || ! test -s origin/pivot.json; then finish_early origin no-original-t4; fi
waitmark ready-for-snapshot-4; waitmark branch-anchor.ready
python3 qmp.py "$r" save origin >origin/save.jsonl
watch credit
python3 qmp.py "$r" resume >credit/resume.jsonl
touch credit/start
if ! wait "$worker"; then finish_early credit technical-controller-exclusion; fi
waitmark worker-exit.txt || true
"${g[@]}" "sudo -n sh -ec 'chroot $v/wine env DISPLAY=:73 scrot -o /capture/terminal-original.png'" || true
snapshot_raw credit
if ! test -s credit/endpoint.json; then echo technical-unknown-endpoint >disposition; else echo natural-credit-complete >disposition; fi
date -u +%s.%N >completed
