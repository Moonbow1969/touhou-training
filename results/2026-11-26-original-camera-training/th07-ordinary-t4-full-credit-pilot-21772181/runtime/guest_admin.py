import re, shlex, subprocess, sys
from pathlib import Path

work=Path(__file__).resolve().parent
repo=work.parents[3]
case=(work/'vm.private.txt').read_text().strip()
assert re.fullmatch(r'/var/tmp/toho-th07-branch-wh1\.[A-Za-z0-9]{8}',case)
host=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(repo/'work/th14-accelerator-known-hosts'),'pi@accelerator.taild41ebc.ts.net']
guest=['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+case+'/guest-known-hosts','-i',case+'/management-key','-p','24460','ubuntu@127.0.0.1','sudo -n bash -s']
def run(script,timeout=180):
    return subprocess.check_output(host+[shlex.join(guest)],input=script.encode(),timeout=timeout)
if __name__=='__main__':
    if sys.argv[1]=='pin':
        data='''set -eu
umask 077
test ! -e guest-known-hosts
ssh-keyscan -t ed25519 -p 24460 127.0.0.1 2>/dev/null > guest-scanned.pub
f=$(ssh-keygen -lf guest-scanned.pub | awk '{print $2}')
test "${#f}" -gt 40 && grep -qF "$f" guest-console.log
mv guest-scanned.pub guest-known-hosts'''
        subprocess.run(host+['cd '+case+' && bash -s'],input=data.encode(),check=True)
    if sys.argv[1]=='boot-original':
        code=(repo/'work/th07-vm-private/mount-new.sh').read_text()
        code=code.replace('mount -t squashfs -o loop,ro "$g/native-v6.fs" "$v/lower"','mount -t squashfs -o ro "$runtime_device" "$v/lower"')
        before='''set -eu
umask 077
G=/var/tmp/th07-original-branch
test ! -e "$G"
mkdir -m 700 "$G" "$G/original"
mount -o ro /dev/disk/by-label/TH07_ORIGINAL "$G/original"
(cd "$G/original" && sha256sum -c manifest.sha256)
runtime_device=$(blkid -t TYPE=squashfs -o device)
test "$(echo "$runtime_device" | wc -l)" -eq 1
test "$(blockdev --getro "$runtime_device")" -eq 1
'''
        print(run(before+code).decode())
