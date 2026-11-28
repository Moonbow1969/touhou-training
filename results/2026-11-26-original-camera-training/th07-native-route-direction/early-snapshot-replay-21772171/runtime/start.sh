#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$(realpath "$(dirname "$0")")
[[ "$root" =~ ^/var/tmp/toho-th07-branch-eq1\.[[:alnum:]]+$ ]]
cd "$root"
image=moonbow-th08-qemu:261127
name="moonbow-th07-branch-eq1-${root##*.}"
base="$root/noble-server-cloudimg-amd64.img"
runtime="$root/native-v6.fs"
port=24459
kvm_uid=$(stat -c %g /dev/kvm)
memory_kb=$(awk '$1 == "MemAvailable:" { print $2 }' /proc/meminfo)
disk_kb=$(df -Pk "$root" | awk 'NR == 2 {print $4}')
test "$memory_kb" -gt 11534336
test "$disk_kb" -gt 100663296
test -f "$base" && test -f "$runtime"
test "$(docker image inspect "$image" --format '{{.Descriptor.digest}}')" = sha256:bac5b7a173c4be56c7c5f07af0ceef3d31912146c104b18f2ee674754cec18e7
test "$(docker image inspect "$image" --format '{{.RootFS.Layers}}')" = '[sha256:b9a65b3c65ab22d490085bd0bf5490e2409da8748b406870f2463bdc41cd6795 sha256:648796e8ef0a13f09ea89a38db3f23d654a8795674a911a936c284460aaebd2f]'
sha256sum -c immutable-media.sha256
test ! -e seed && test ! -e management-key && test ! -e container-id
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
"${helper[@]}" --entrypoint qemu-img "$image" create -f qcow2 -F qcow2 -b /backing/os.qcow2 /case/stage.qcow2 5G
sha256sum seed.iso th07.iso > fresh-media.sha256
docker run -d --name "$name" --init --network host --cpuset-cpus=28,29 --cpus=2 --ulimit fsize=7516192768:7516192768 --memory=2300m --pids-limit=128 --read-only \
    --tmpfs /tmp:mode=1777,size=64m --cap-drop ALL --security-opt no-new-privileges \
    --device /dev/kvm --user "$(id -u):$(id -g)" --group-add "$kvm_uid" "${mounts[@]}" \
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
