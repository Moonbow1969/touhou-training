"""A separate, passive contact reader for an original TRAIN worker."""

import json
from pathlib import Path
import subprocess
import time


class OrdinaryContactWitness:
    def __init__(self, output, container):
        self.path = Path(output)/"contact-observer"
        self.path.mkdir()
        self.container = container

    def start(self):
        body = ("set -eu; cd /capture/contact-observer; "
                "window=$(cat /capture/window); pid=$(xdotool getwindowpid \"$window\"); "
                "exec /tool/ordinary-contact \"$pid\" original-contact.csv stop-contact")
        with (self.path/"original-contact-sensor.log").open("xb") as out:
            self.process = subprocess.Popen(["docker","exec",self.container,"sh","-c",body],
                                            stdout=out,stderr=subprocess.STDOUT)
        limit = time.monotonic()+2
        while not (self.path/"contact-ready").is_file():
            if self.process.poll() is not None or time.monotonic() >= limit:
                raise RuntimeError("Passive original contact reader could not open the verified game")
            time.sleep(.02)

    def close(self):
        (self.path/"stop-contact").touch(exist_ok=False)
        self.process.wait(timeout=8)
        with (self.path/"contact-sensor-exit.json").open("x",encoding="utf-8",newline="\n") as stream:
            json.dump(dict(observer_exit=self.process.returncode), stream)
            stream.write("\n")
