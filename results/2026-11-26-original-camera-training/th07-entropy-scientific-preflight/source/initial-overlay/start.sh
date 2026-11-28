#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "$(dirname "$0")")
[[ "$root" =~ ^/var/tmp/toho-th07-route-ent\.[[:alnum:]]{8}$ ]]
test "$(stat -c %u "$root")" = "$(id -u)"
test "$(stat -c %a "$root")" = 700
cd "$root"
image=moonbow-th08-qemu:261127
image_id=sha256:1240afc58ee1c12623375366646ef37b3327667537c588cbbb58d5e8ece4d601
name="moonbow-th07-route-ent-${root##*.}"
base="$root/noble-server-cloudimg-amd64.img"
runtime="$root/native-v6.fs"
port=24451
test -c /dev/kvm && test -r /dev/kvm && test -w /dev/kvm
test "$(awk '$1 == "MemAvailable:" { print $2 }' /proc/meminfo)" -ge 4194304
test "$(df -Pk "$root" | awk 'NR == 2 {print $4}')" -ge 20971520
test "$(cat /sys/devices/system/cpu/cpu3/topology/core_id)" != "$(cat /sys/devices/system/cpu/cpu5/topology/core_id)"
test "$(docker image inspect "$image" --format '{{.Id}}')" = "$image_id"
sha256sum -c immutable-media.sha256
test ! -e seed && test ! -e management-key && test ! -e container-id
test ! -e stage.qcow2
if ss -H -ltn "sport = :$port" | grep -q .; then exit 11; fi
if docker container inspect "$name" >/dev/null 2>&1; then exit 12; fi

mkdir seed
ssh-keygen -q -t ed25519 -N '' -C th07-entropy-private -f management-key
printf 'instance-id: %s\nlocal-hostname: th07-native-branch\n' "$name" > seed/meta-data
{
    cat <<'EOF'
#cloud-config
datasource_list: [NoCloud, None]
disable_root: true
ssh_pwauth: false
package_update: false
package_upgrade: false
users:
  - default
ssh_authorized_keys:
EOF
    printf '  - '
    cat management-key.pub
} > seed/user-data

mounts=(--mount "type=bind,src=$root,dst=/case" --mount "type=bind,src=$base,dst=/backing/os.qcow2,readonly")
helper=(docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges --user "$(id -u):$(id -g)" "${mounts[@]}")
"${helper[@]}" --entrypoint xorriso "$image" -as mkisofs -quiet -volid cidata -rock -output /case/seed.iso /case/seed
"${helper[@]}" --entrypoint qemu-img "$image" create -f qcow2 -F qcow2 -b /backing/os.qcow2 /case/stage.qcow2 5G
sha256sum seed.iso th07.iso > fresh-media.sha256
docker run -d --name "$name" --init --network host --cpuset-cpus=3,5 --cpus=2 \
    --ulimit fsize=7516192768:7516192768 --memory=2300m --memory-swap=2300m --pids-limit=128 --read-only \
    --tmpfs /tmp:mode=1777,size=64m --cap-drop ALL --security-opt no-new-privileges \
    --device /dev/kvm --user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/kvm)" "${mounts[@]}" \
    --mount "type=bind,src=$runtime,dst=/backing/native-v6.fs,readonly" "$image" \
    -machine pc,accel=kvm -cpu host -m 1664 -smp 2 -display none -monitor none -nodefaults -no-reboot \
    -rtc base=utc,clock=vm -serial file:/case/guest-console.log -qmp unix:/case/game-qmp.sock,server=on,wait=off \
    -drive file=/case/stage.qcow2,if=none,id=os,format=qcow2,cache=none -device virtio-blk-pci,drive=os,bootindex=0 \
    -drive file=/case/seed.iso,media=cdrom,readonly=on,format=raw \
    -drive file=/backing/native-v6.fs,if=none,id=runtime,readonly=on,format=raw -device virtio-blk-pci,drive=runtime \
    -drive file=/case/th07.iso,if=none,id=game,readonly=on,format=raw -device virtio-blk-pci,drive=game \
    -netdev "user,id=private,restrict=on,hostfwd=tcp:127.0.0.1:$port-:22" -device virtio-net-pci,netdev=private > container-id
printf '%s\n' "$name" > container-name.txt
docker inspect --format '{{.State.Status}}' "$name"
