"""Wire a prospectively registered delay probe into an isolated original controller."""

from pathlib import Path
import sys


def prepare(path):
    source = path.read_text(encoding="utf-8")
    actor = "proc=subprocess.Popen(['docker','exec','-i',name,'/tool/record_actor']"
    launch = """assert plan['role'] == 'engineering' and plan['budget_ms'] == 1500
probe_sequence = int(plan['delay_sequence'])
probe_seconds = float(plan['delay_seconds'])
assert probe_sequence == 16 and probe_seconds == 1.05
actor_args=['docker','exec','-i','-e',f"TH07_NATIVE_RESPONSE_BUDGET_MS={plan['budget_ms']}",name,'/tool/record_actor']
proc=subprocess.Popen(actor_args"""
    send = "            proc.stdin.write(struct.pack('<I',mask));proc.stdin.flush()"
    simulated = """            if i == probe_sequence:
                print(f'ENGINEERING_RESPONSE_DELAY seq={i} tick={tick} seconds={probe_seconds}', flush=True)
                time.sleep(probe_seconds)
""" + send
    if source.count(actor) != 1 or source.count(send) != 1:
        raise ValueError("The exact original controller changed")
    result = source.replace(actor, launch).replace(send, simulated)
    compile(result, str(path), "exec")
    path.write_text(result, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
