#!/bin/bash
set -euo pipefail
umask 077

test "$(id -u)" -eq 0
root=/var/tmp/th07-original-branch
mkdir -m 700 "$root"
mkdir "$root"/{runtime,original,wine-lower,wine-upper,wine-work,wine,capture,tools}
mount -o ro /dev/disk/by-label/MOONBOW_GAME "$root/runtime"
mount -o ro /dev/disk/by-label/TH07_ORIGINAL "$root/original"
(cd "$root/original"; sha256sum -c manifest.sha256) > "$root/capture/asset-verification.log"
mount -t squashfs -o loop,ro "$root/runtime/wine-runtime.sqfs" "$root/wine-lower"
mount -t overlay overlay -o "lowerdir=$root/wine-lower,upperdir=$root/wine-upper,workdir=$root/wine-work" "$root/wine"
wine="$root/wine"
mkdir -p "$wine"/{proc,sys,dev,capture,input,tool,tools}
mount -t proc proc "$wine/proc"
mount --rbind /dev "$wine/dev"
mount --make-rslave "$wine/dev"
mount --rbind /sys "$wine/sys"
mount --make-rslave "$wine/sys"
mount --bind "$root/capture" "$wine/capture"
mount --bind "$root/original" "$wine/input"
mount -o remount,bind,ro "$wine/input"
mount --bind "$root/original" "$wine/tool"
mount -o remount,bind,ro "$wine/tool"
cp "$1" "$wine/tools/start.sh"
install -m 755 "$root/original/practice-actor" "$wine/practice-actor"
chroot "$wine" /bin/sh -ec 'command -v Xvfb; command -v scrot; command -v xdotool; command -v wine; command -v pulseaudio; command -v pactl' > "$root/capture/runtime-programs.log"
nohup chroot "$wine" /usr/bin/env HOME=/root WINEPREFIX=/tmp/th07-branch-prefix /bin/sh /tools/start.sh </dev/null >> "$root/capture/game-launch.log" 2>&1 &
printf '%s\n' "$!" > "$root/capture/wine-bootstrap.pid"
