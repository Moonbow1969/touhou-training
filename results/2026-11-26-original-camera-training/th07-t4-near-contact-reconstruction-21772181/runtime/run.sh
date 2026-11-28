#!/bin/bash
set -euo pipefail
umask 077
root=$(realpath ..); vm=$(dirname "$root")
[[ ${vm} =~ ^/var/tmp/toho-th07-branch-wh1\.[[:alnum:]]{8}$ ]]
test "${root##*/}" = focus
test "$(sha256sum registration.json | cut -d' ' -f1)" = 6ec868f1f32a0e47be2f3f47c7db4df673d063064465999d6471b44c2ee59669
test "$(sha256sum "$root/parent.ts" |cut -d' ' -f1)" = a6e1dec1625af50e214f141a4e405795fbdae905d78c4b887e423de0bca6a77e
test ! -e ready
trap 'python3 "$root/qmp.py" "$vm" pause >final-paused.jsonl || true' EXIT
taskset -c 26 python3 -u replay.py >host-replay.log 2>&1 & worker=$!
for i in $(seq 1 150);do test ! -s host-replay.log || kill -0 "$worker"; test ! -f ready ||break;sleep .05;done
test -f ready
python3 "$root/qmp.py" "$vm" restore origin >restored-t4.jsonl
python3 "$root/qmp.py" "$vm" resume >resumed.jsonl
touch go
wait "$worker"
g=(ssh -T -o BatchMode=yes -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$vm/guest-known-hosts" -i "$vm/management-key" -p 24460 ubuntu@127.0.0.1)
"${g[@]}" "sudo -n bash -ec 'cd /var/tmp/th07-original-branch/native-v6/capture-direction-21772181;for i in \$(seq 1 200);do test ! -f worker-exit.txt ||break; sleep .05;done;test -f worker-exit.txt;tar czf - --exclude=policy.sock .'" > native-actual.tgz
date -u +%s.%N >completed
