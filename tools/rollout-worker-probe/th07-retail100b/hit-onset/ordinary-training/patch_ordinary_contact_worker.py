"""Add exact passive player observations to a qualified original worker copy."""

import hashlib
from pathlib import Path
import sys


def patch_driver(path, fingerprint):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != fingerprint:
        raise ValueError("The original full-credit worker changed")
    source = raw.decode()
    pairs = (
        ("import torch\n", "import torch\nfrom ordinary_contact_witness import OrdinaryContactWitness\n"),
        ("# Enter ordinary play from the preverified shot selector.",
         "contact = OrdinaryContactWitness(out, name)\ncontact.start()\n"
         "# Enter ordinary play from the preverified shot selector."),
        ("time.sleep(1.3);snap(name,", "    contact.close()\ntime.sleep(1.3);snap(name,"),
    )
    for before,after in pairs:
        if source.count(before)!=1:
            raise ValueError("Expected the qualified original control loop")
        source=source.replace(before,after)
    compile(source,str(path),"exec")
    path.write_bytes(source.encode())


if __name__ == "__main__":
    patch_driver(Path(sys.argv[1]),sys.argv[2])
