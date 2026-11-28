"""Log a bounded, passive second camera in one original Game Start."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import threading
import time


PACKET = struct.Struct("<6IQ")
class OrdinaryShadow:
    def __init__(self, output, container, arm_tick=128):
        if arm_tick < 128 or arm_tick % 4:
            raise ValueError("Expected a registered native Stage 1 decision boundary")
        self.folder = Path(output) / "presentation-shadow"
        self.folder.mkdir()
        self.container = container
        self.arm_tick = arm_tick
        self.process = None
        self.thread = None
        self.handshake_sent = False
        self.last_tick = None
        self.done = False
        self.commands = []
        self.events = []

    def start(self):
        if self.arm_tick == 128:
            self.spawn_probe()

    def spawn_probe(self):
        command = (
            "set -eu; cd /capture/presentation-shadow; "
            "window=$(cat /capture/window); pid=$(xdotool getwindowpid \"$window\"); "
            "test \"$(cat /proc/$pid/comm)\" = th07.exe; "
            f"exec /tool/render_fence \"$window\" 600000 traffic.csv \"$pid\" ordinary {self.arm_tick}"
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
        if self.arm_tick > 128 and self.thread is None and self.arm_tick-160 <= tick <= self.arm_tick:
            self.thread = threading.Thread(target=self.spawn_probe, name="original-display-observer", daemon=True)
            self.thread.start()
        if tick != self.arm_tick or self.handshake_sent:
            return
        self.handshake_sent = True
        record = PACKET.pack(kind, index, tick, word, spares, bombs, camera_ns)
        pending = self.folder / "arm.pending"
        with pending.open("xb") as stream:
            stream.write(record)
        pending.rename(self.folder / "arm.native")
        self.events.append(dict(arm_native_tick=tick, packet_seq=index,
                                arm_monotonic_ns=time.monotonic_ns(), current_word=word))

    def observe_selected(self,tick):
        if not self.handshake_sent or self.done or tick<self.arm_tick+4:
            return None
        start=time.monotonic_ns()
        expected=tick-1
        slot=(expected//4)%4
        result=dict(start_ns=start,slot=slot,expected_read_tick=expected)
        try:
            with (self.folder/f'causal-slot-{slot}.bin').open('rb',buffering=0) as stream:
                data=stream.read(13945)
        except FileNotFoundError:
            result['status']='no_published_slot'
        except OSError as e:
            result.update(status='read_error',errno=e.errno)
        else:
            if len(data)!=13944:
                result['status']='incomplete_packet'
            else:
                m=struct.unpack_from('<16I3Q4I2Q',data)
                result.update(native_read_tick=m[4],ordinal=m[0],retry=m[19],wire_read_sequence=m[3])
                if m[4]!=expected or m[9]!=expected:
                    result['status']='requested_native_tick_unavailable'
                elif not (m[8]==m[13]==m[20]==1 and m[5]==m[10]==1 and m[6:8]==m[11:13] and m[21]==0 and m[22]>0):
                    result['status']='invalid_native_or_wire_certificate'
                else:
                    result.update(status='observed',packet_sha256=hashlib.sha256(data).hexdigest())
        result['complete_ns']=time.monotonic_ns()
        return result

    def action_deadline(self, index, tick, word, image, mask, inference_ns, external_ack):
        if self.handshake_sent and self.last_tick is not None and tick < self.last_tick and not self.done:
            self.done=True
            (self.folder/'capture.stop').touch(exist_ok=True)
        self.last_tick=tick
        if not self.handshake_sent or self.done or tick < self.arm_tick+4:
            return
        if tick > 88000:
            self.done = True
            (self.folder/'capture.stop').touch(exist_ok=True)
            return
        entry = dict(external_ack=external_ack,before_inference_ns=inference_ns, packet_seq=index, native_tick=tick, current_word=word, requested_mask=mask,
                     old_gray_sha256=hashlib.sha256(image.tobytes()).hexdigest())
        entry["action_send_monotonic_ns"] = time.monotonic_ns()
        self.commands.append(entry)

    def close(self):
        (self.folder/'capture.stop').touch(exist_ok=True)
        if self.thread is not None:
            self.thread.join(timeout=2.2)
        code = None
        if self.process is not None:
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
            json.dump(dict(origin_tick=self.arm_tick, first_expected_tick=self.arm_tick+4,
                           last_expected_tick=88000, probe_exit=code,
                           events=self.events, commands=self.commands), log, indent=2)
            log.write("\n")
