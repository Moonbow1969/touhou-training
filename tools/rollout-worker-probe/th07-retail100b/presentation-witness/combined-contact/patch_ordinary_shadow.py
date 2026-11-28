"""Add only passive hooks to the qualified original Normal driver copy."""

import argparse
import hashlib
from pathlib import Path


def patch(path, fingerprint):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != fingerprint:
        raise ValueError("The qualified original Normal driver changed")
    source = raw.decode()
    edits = (
        ("import torch\n", "import torch\nfrom ordinary_shadow_observations import OrdinaryShadow\n"),
        ("# Enter ordinary play from the preverified shot selector.",
         "shadow = OrdinaryShadow(out, name, plan.get('shadow_arm_tick',128))\nshadow.start()\n"
         "# Enter ordinary play from the preverified shot selector."),
        ("            x=torch.from_numpy(image).float()/255",
         "            shadow.maybe_arm(kind, i, tick, word, spares, bombs, ns)\n"
         "            x=torch.from_numpy(image).float()/255"),
        ("            heads=actor_forward(obs)",
         "            external_ack=shadow.observe_selected(tick)\n            inference_ns=time.monotonic_ns()\n            heads=actor_forward(obs)"),
        ("            proc.stdin.write(struct.pack('<I',mask));proc.stdin.flush()",
         "            shadow.action_deadline(i, tick, word, image, mask, inference_ns, external_ack)\n"
         "            proc.stdin.write(struct.pack('<I',mask));proc.stdin.flush()"),
        ("time.sleep(1.3);snap(name,", "    shadow.close()\ntime.sleep(1.3);snap(name,"),
    )
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError("Original controller copy cannot be bound to a passive observer")
        source = source.replace(before, after)
    compile(source, str(path), "exec")
    staged = path.with_suffix(".next")
    with staged.open("xb") as output:
        output.write(source.encode())
    staged.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("fingerprint")
    args = parser.parse_args()
    patch(args.path, args.fingerprint)
