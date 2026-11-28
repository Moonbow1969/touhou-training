"""Build the same causal-cache driver from the measured Momentum/Entropy parent driver."""

import argparse
import hashlib
import json
from pathlib import Path

from patch_worker import SOURCES, build


BASELINE = "e6b816d17f0bb54a018c1bbe2b64b86f5e4a108833f3dd81f29137051994b47c"
CAPTURE_ROSTER = "fb6691ecb2e6619a3661df8ac04d5131836c722a8c9aeac5ad37dd0e13972c25"
CLOCK_AND_IO = (
    "torch.set_num_threads(1)", "torch.set_num_interop_threads(1)",
    "assert plan['budget_ms'] == 1500", "kind,i,tick,word,spares,bombs,ns=struct.unpack('<6IQ',exact(32))",
    "image=np.frombuffer(exact(112*96),'u1').copy().reshape(112,96)",
    "action=[int(torch.multinomial(h.softmax(-1),1,generator=generator)) for h in heads[:4]]",
    "mask=(16,0,32)[move//3]|(64,0,128)[move%3]|(4*focus)|shoot|(2*bomb)",
    "proc.stdin.write(struct.pack('<I',mask));proc.stdin.flush()", "contact.close()",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(original, roster, output):
    if sha(original) != BASELINE or sha(roster) != CAPTURE_ROSTER:
        raise ValueError("The signed same-host driver or original reference roster changed")
    plan = json.loads(roster.read_bytes())
    hosts = ("momentum", "entropy")
    if any(plan["host_asset_sha256"][host]["record/tool/play_record.py"] != BASELINE for host in hosts):
        raise ValueError("The two enrolled hosts do not share the pinned packet driver")
    seed_sources = original.read_text(encoding="utf-8")
    output.mkdir()
    built = output/"play_record.py"
    SOURCES["momentum"] = BASELINE
    build("momentum", original, built)
    patched = built.read_text(encoding="utf-8")
    if any(seed_sources.count(key) != 1 or patched.count(key) != 1 for key in CLOCK_AND_IO):
        raise ValueError("The cache port changed the native packet, inference draw or input application")
    audit = dict(status="local-only native driver build",hosts=list(hosts),
                 original_reference_protocol_sha256=CAPTURE_ROSTER,base_driver_sha256=BASELINE,
                 new_driver_sha256=sha(built),cache_source_sha256=sha(Path(__file__).with_name("visual_history.py")),
                 patch_source_sha256=sha(Path(__file__).with_name("patch_worker.py")),preserved_lines=list(CLOCK_AND_IO),
                 scope="Use this single copied driver plus exact VisualHistory with each three-input policy loaded from its own enrolled digest. C binaries and observer unchanged.",
                 deployment="No files uploaded, no game launched. Isolated host smoke still needed before scoring originals.")
    (output/"native-worker-build.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("original","roster","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    prepare(**vars(parser.parse_args()))
