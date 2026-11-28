set -eu
umask 077
base=/var/tmp/th07-original-branch
test ! -e "$base"; mkdir -m700 "$base" "$base/original"
mount -o ro /dev/disk/by-label/TH07_ORIGINAL "$base/original"
(cd "$base/original" && sha256sum -c manifest.sha256 >&2)
runtime=$(blkid -t TYPE=squashfs -o device)
test "$(echo "$runtime"|wc -l)" = 1
test "$(blockdev --getro "$runtime")" = 1
set -eu
g=/var/tmp/th07-original-branch
v="$g/native-v6"
mkdir -p "$v/lower" "$v/upper" "$v/work" "$v/wine" "$v/capture"
mount -t squashfs -o ro "$runtime" "$v/lower"
mount -t overlay overlay -o "lowerdir=$v/lower,upperdir=$v/upper,workdir=$v/work" "$v/wine"
for dir in dev sys; do mount --rbind "/$dir" "$v/wine/$dir"; mount --make-rslave "$v/wine/$dir"; done
mount -t proc proc "$v/wine/proc"
for dir in tool input capture tools; do mkdir -p "$v/wine/$dir"; done
mount --bind "$v/capture" "$v/wine/capture"
for f in th07.exe th07.dat thprac.exe; do
   case "$f" in thprac.exe) dir=tool;; *) dir=input;; esac
   touch "$v/wine/$dir/$f"
   mount --bind "$g/original/$f" "$v/wine/$dir/$f"
   mount -o remount,bind,ro "$v/wine/$dir/$f"
done

cd "$v/wine"
sha256sum input/th07.exe input/th07.dat
install -m755 /tmp/rgb-fixture ./tool/route-color-fixture
test "$(sha256sum tool/route-color-fixture|cut -d ' ' -f1)" = a5ba23b8137f47b985fb8511e712a7705ea71688755eecab533fb37dcc3adc89
chroot . /tool/route-color-fixture --rgb-fixture
chroot . /bin/sh -ec 'wine --version; command -v Xvfb; command -v xdotool'
if pgrep -x th07.exe >/dev/null; then exit 19; fi
echo original-processes=0
