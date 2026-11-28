"""Select an original-camera intervention relative to a verified first contact."""

import json
from pathlib import Path

from contact_pivot import use
from replay_contact import sha


def choose(folder):
    registration = json.loads((folder / "protocol.json").read_bytes())
    lead = registration["reference_contact_lookback"]
    if registration["reference_miss_lookback"] != lead + 15:
        raise ValueError("The original-contact and native-counter lookbacks do not match the calibrated lead")
    proof = use(folder, lead)
    path = folder / "contact-pivot-proof.json"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(proof, stream, indent=2)
        stream.write("\n")
    if not proof["eligible"]:
        raise ValueError(proof["reason"])
    trace = [json.loads(line) for line in (folder / "source/decisions.ndjson").read_bytes().splitlines()]
    pivot = next(row for row in trace if row["index"] == proof["index"])
    if (pivot["kind"] != 1 or pivot["tick"] != proof["tick"] or pivot["camera_sha256"] != proof["camera_sha256"]
            or trace[-1]["kind"] != 2 or pivot["spares"] or pivot["bombs"]):
        raise ValueError("The witnessed original contact does not match its earlier camera or zero-stock reference")
    pivot.update(reference_native_miss_counter_tick=proof["first_committed_miss"],
                 reference_native_terminal_tick=trace[-1]["tick"], reference_contact_tick=proof["first_contact"],
                 contact_proof_sha256=sha(path))
    with (folder / "reference-pivot.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(pivot, stream, indent=2)
        stream.write("\n")
    print(json.dumps(pivot))


if __name__ == "__main__":
    choose(Path.cwd())
