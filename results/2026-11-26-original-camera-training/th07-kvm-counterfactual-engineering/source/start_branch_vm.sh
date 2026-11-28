#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "$(dirname "$0")")
[[ "$root" =~ ^/var/tmp/toho-th07-branch\.[[:alnum:]]+$ ]]
cd "$root"
image=moonbow-th08-qemu:261127
name="moonbow-th07-branch-${root##*.}"
source=/var/tmp/moonbow-th08-qemu-261127
base="$source/vm/noble-server-cloudimg-amd64.img"
runtime="$source/game-vm/asset.iso"
port=24407
kvm_uid=$(stat -c %g /dev/kvm)
memory_kb=$(awk '$1 == "MemAvailable:" { print $2 }' /proc/meminfo)
disk_kb=$(df -Pk "$root" | awk 'NR == 2 {print $4}')
test "$memory_kb" -gt 7340032
test "$disk_kb" -gt 8388608
test -f "$base" && test -f "$runtime"
test -s assets/manifest.sha256
(cd assets && sha256sum -c manifest.sha256)
if ss -H -ltn "sport = :$port" | grep -q .; then exit 11; fi
if docker container inspect "$name" >/dev/null 2>&1; then exit 12; fi
test ! -e stage.qcow2
mkdir seed
ssh-keygen -q -t ed25519 -N '' -C th07-branch-private -f management-key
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
helper=(docker run --rm --network none --user "$(id -u):$(id -g)" "${mounts[@]}")
"${helper[@]}" --entrypoint xorriso "$image" -as mkisofs -quiet -volid cidata -rock -output /case/seed.iso /case/seed
"${helper[@]}" --entrypoint xorriso "$image" -as mkisofs -quiet -volid TH07_ORIGINAL -joliet -rock -output /case/th07.iso /case/assets
"${helper[@]}" --entrypoint qemu-img "$image" create -f qcow2 -F qcow2 -b /backing/os.qcow2 /case/stage.qcow2 5G
sha256sum seed.iso th07.iso > fresh-media.sha256
docker run -d --name "$name" --init --network host --cpus=2 --memory=2800m --pids-limit=128 --read-only \
    --tmpfs /tmp:mode=1777,size=64m --cap-drop ALL --security-opt no-new-privileges \
    --device /dev/kvm --user "$(id -u):$(id -g)" --group-add "$kvm_uid" "${mounts[@]}" \
    --mount "type=bind,src=$runtime,dst=/backing/runtime.iso,readonly" "$image" \
    -machine pc,accel=kvm -cpu host -m 2200 -smp 2 -display none -monitor none -nodefaults -no-reboot \
    -rtc base=utc,clock=vm -serial file:/case/guest-console.log -qmp unix:/case/game-qmp.sock,server=on,wait=off \
    -drive file=/case/stage.qcow2,if=none,id=os,format=qcow2,cache=none -device virtio-blk-pci,drive=os,bootindex=0 \
    -drive file=/case/seed.iso,media=cdrom,readonly=on,format=raw \
    -drive file=/backing/runtime.iso,if=none,id=runtime,readonly=on,format=raw -device virtio-blk-pci,drive=runtime \
    -drive file=/case/th07.iso,if=none,id=game,readonly=on,format=raw -device virtio-blk-pci,drive=game \
    -netdev "user,id=private,restrict=on,hostfwd=tcp:127.0.0.1:$port-:22" -device virtio-net-pci,netdev=private > container-id
printf '%s\n' "$name" > container-name.txt
docker inspect --format '{{.State.Status}}' "$name"
