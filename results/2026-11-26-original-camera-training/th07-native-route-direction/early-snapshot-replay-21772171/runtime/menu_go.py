import sys,time
from guest_admin import repo, work, host, case
import subprocess
for i in range(90):
 result=subprocess.run(host+["test -s "+case+"/guest-console.log && grep -q 'BEGIN SSH HOST KEY FINGERPRINTS' "+case+"/guest-console.log"],capture_output=True)
 if result.returncode==0: break
 time.sleep(1)
subprocess.run([sys.executable,str(work/"guest_admin.py"),"pin"],check=True)
subprocess.run([sys.executable,str(work/"guest_admin.py"),"boot-original"],check=True)
subprocess.run([sys.executable,str(work/"verify_menu.py")],check=True)
