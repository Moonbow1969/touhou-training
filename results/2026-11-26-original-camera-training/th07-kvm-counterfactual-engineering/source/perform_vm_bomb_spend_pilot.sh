#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "$(dirname "$0")")
[[ "$root" =~ ^/var/tmp/toho-th07-branch\.[[:alnum:]]+$ ]]
cd "$root"
test -s accepted-bomb-spend-pilot.json
test "$(sha256sum branch-actor | cut -d' ' -f1)" = c8508dfb7641a75743f1923535bbdccefca200f019ab7a2a2bd38fbe95729638
guest_opts=(-i management-key -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=guest-known-hosts)
guest=(ssh -T -p 24407 "${guest_opts[@]}" ubuntu@127.0.0.1)
scp -q -P 24407 "${guest_opts[@]}" branch-actor guest_bomb_branch_driver.py id3-prefix.json ubuntu@127.0.0.1:/tmp/
wine=/var/tmp/th07-original-branch/native-v6/wine
capture=/var/tmp/th07-original-branch/native-v6/capture-bomb-spend-pilot
mkdir -m 700 bomb-spend-pilot
"${guest[@]}" "sudo install -m755 /tmp/branch-actor '$wine/branch-actor'"
"${guest[@]}" "sudo bash -c 'nohup python3 /tmp/guest_bomb_branch_driver.py $wine $capture /tmp/id3-prefix.json --bomb-pilot --anchor-index 92 >$capture/branch-controller.log 2>&1 </dev/null & echo \$! > $capture/branch-controller.pid'"
"${guest[@]}" "sudo bash -ec 'for i in \$(seq 1 100); do if test -f $capture/branch-controller-ready; then exit 0; fi; sleep .04; done; exit 1'"
"${guest[@]}" "sudo chroot '$wine' /usr/bin/env HOME=/root DISPLAY=:73 /bin/sh -ec 'xdotool keyup Left Right Up Down Shift_L z x; xdotool keydown z; sleep .08; xdotool keyup z'"
"${guest[@]}" "sudo bash -ec 'for i in \$(seq 1 340); do if test -f $capture/branch-anchor.ready && test -s $capture/branch-anchor-frame.json; then cat $capture/branch-anchor.ready $capture/branch-anchor-frame.json; exit 0; fi; sleep .05; done; exit 1'" > bomb-spend-pilot/anchor-original-state.txt
python3 branch_qmp.py "$root" save --spend-pilot > bomb-spend-pilot/original-save.jsonl

for arm in hold cast; do
    if [[ "$arm" = cast ]]; then
        python3 branch_qmp.py "$root" restore --spend-pilot > bomb-spend-pilot/original-restore.jsonl
    fi
    python3 branch_qmp.py "$root" resume > "bomb-spend-pilot/$arm-resume.jsonl"
    "${guest[@]}" "sudo bash -ec 'test -s $capture/branch-anchor.ready; test ! -e $capture/branch-choice.txt; cat $capture/branch-anchor.ready; printf \"$arm\\n\" > $capture/branch-choice.pending; mv $capture/branch-choice.pending $capture/branch-choice.txt'" > "bomb-spend-pilot/$arm-anchor.txt"
    "${guest[@]}" "sudo bash -ec 'for i in \$(seq 1 500); do if test -s $capture/branch-worker-exit.txt; then test \"\$(cat $capture/branch-worker-exit.txt)\" = 0; exit; fi; sleep .05; done; exit 1'"
    mkdir -m 700 "bomb-spend-pilot/$arm"
    "${guest[@]}" "sudo tar -cf - -C '$capture' branch-original-ledger.ndjson branch-original-gray.bin branch-anchor-camera.bin branch-anchor-frame.json archive.sealed events.bin native-input.csv applied.csv native-cutoff.csv branch-controller.log observer-distribution.csv practice-record-prefix.bin" \
        | tar -xf - -C "bomb-spend-pilot/$arm"
    (cd "bomb-spend-pilot/$arm" && sha256sum *.ndjson *.bin *.csv *.json) > "bomb-spend-pilot/$arm.sha256"
done
python3 branch_qmp.py "$root" pause > bomb-spend-pilot/paused-after-branch.jsonl
