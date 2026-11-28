"""Add explicitly registered arm selection to an isolated qualified worker copy."""

import hashlib
from pathlib import Path
import sys


INPUT_HASHES = {
    "7f4a2274f09587694ce25978a5307b61d603549d63ff302d663d672a429831c6",
    "cafc9387eb697fda214e2c2f2f4d00362d9da47afd2f2fee841f8d5e42625ac0",
}
LOOKUP = "if len(sys.argv)==3:"
REGISTERED = """registered_arm = len(sys.argv) == 4 and sys.argv[2] == '--registered-arm'
if registered_arm:
    rows = json.loads((root / 'record/protocol.json').read_bytes())['lanes']
    plan, = (row for row in rows if row['seed'] == seed and row['arm'] == sys.argv[3])
elif len(sys.argv)==3:"""
VERIFY = "assert hashlib.sha256(policy.read_bytes()).hexdigest()==plan['sha256']"
REGISTERED_POLICY = """if registered_arm:
    policy = root / 'record/policies' / (plan['arm'] + '.ts')
""" + VERIFY


def patch(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() not in INPUT_HASHES:
        raise ValueError("The qualified original Game Start worker changed")
    program = source.decode("utf-8")
    if program.count(LOOKUP) != 1 or program.count(VERIFY) != 1:
        raise ValueError("Cannot bind the exact registered arm")
    result = program.replace(LOOKUP, REGISTERED).replace(VERIFY, REGISTERED_POLICY)
    compile(result, str(path), "exec")
    temporary = path.with_suffix(".pending")
    with temporary.open("xb") as stream:
        stream.write(result.encode("utf-8"))
    temporary.replace(path)


if __name__ == "__main__":
    patch(Path(sys.argv[1]))
