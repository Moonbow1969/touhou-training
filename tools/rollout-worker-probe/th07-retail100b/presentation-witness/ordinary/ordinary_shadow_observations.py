"""Log a bounded, passive second camera in one original Game Start."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time


PACKET = struct.Struct("<6IQ")
ORIGIN_TICK = 128
FIRST_SHADOW_TICK = 132
LAST_SHADOW_TICK = 248


class OrdinaryShadow:
    def __init__(self, output, container):
        self.folder = Path(output) / "presentation-shadow"
        self.folder.mkdir()
        self.container = container
        self.handshake_sent = False
        self.done = False
        self.commands = []
        self.events = []

    def start(self):
        command = (
            "set -eu; cd /capture/presentation-shadow; "
            "window=$(cat /capture/window); pid=$(xdotool getwindowpid \"$window\"); "
            "test \"$(cat /proc/$pid/comm)\" = th07.exe; "
            "exec /tool/render_fence \"$window\" 12000 traffic.csv \"$pid\" ordinary 128"
        )
        with (self.folder / "display-probe.log").open("xb") as log:
            self.process = subprocess.Popen(["docker", "exec", self.container, "sh", "-c", command],
                                            stdout=log, stderr=subprocess.STDOUT)
        until = time.monotonic() + 2.0
        while not (self.folder / "render-witness.ready").is_file():
            if self.process.poll() is not None or time.monotonic() >= until:
                self.events.append(dict(display_probe_ready=False, observed_return_code=self.process.poll()))
                return
            time.sleep(.02)
        self.events.append(dict(display_probe_ready=True))

    def maybe_arm(self, kind, index, tick, word, spares, bombs, camera_ns):
        if tick != ORIGIN_TICK or self.handshake_sent:
            return
        self.handshake_sent = True
        record = PACKET.pack(kind, index, tick, word, spares, bombs, camera_ns)
        pending = self.folder / "arm.pending"
        with pending.open("xb") as stream:
            stream.write(record)
        pending.rename(self.folder / "arm.native")
        self.events.append(dict(arm_native_tick=tick, packet_seq=index,
                                arm_monotonic_ns=time.monotonic_ns(), current_word=word))

    def action_deadline(self, index, tick, word, image, mask):
        if not self.handshake_sent or self.done or tick < FIRST_SHADOW_TICK:
            return
        if tick > LAST_SHADOW_TICK:
            self.done = True
            return
        entry = dict(packet_seq=index, native_tick=tick, current_word=word, requested_mask=mask,
                     old_gray_sha256=hashlib.sha256(image.tobytes()).hexdigest())
        entry["action_send_monotonic_ns"] = time.monotonic_ns()
        self.commands.append(entry)

    def close(self):
        try:
            code = self.process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                code = self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                code = self.process.wait()
        with (self.folder / "ordinary-action-deadlines.json").open(
            "x", encoding="utf-8", newline="\n",
        ) as log:
            json.dump(dict(origin_tick=ORIGIN_TICK, first_expected_tick=FIRST_SHADOW_TICK,
                           last_expected_tick=LAST_SHADOW_TICK, probe_exit=code,
                           events=self.events, commands=self.commands), log, indent=2)
            log.write("\n")
