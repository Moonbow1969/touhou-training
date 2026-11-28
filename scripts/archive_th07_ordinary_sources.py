"""Package exact original Game Start records without including runtime assets."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.fit_th07_focus_only import write
from scripts.th07_retail_fragment_intake import require, sha


def archive(study, label):
    require(re.fullmatch(r"[a-z0-9-]+",label) is not None,"Invalid release asset label")
    registration = study/"protocol.json"
    protocol = json.loads(registration.read_bytes())
    registration_sha = sha(registration)
    hosts = sorted({row["host"] for row in protocol["lanes"]})
    archive_receipts = {}
    for host in hosts:
        files = {"protocol.json":registration}
        for row in protocol["lanes"]:
            if row["host"]!=host:
                continue
            original = study/"raw"/f"{row['seed']}-{row['arm']}"
            proof = json.loads((original/"source-transfer.json").read_bytes())
            require(proof["protocol_sha256"]==registration_sha and proof["seed"]==row["seed"]
                    and proof["host"]==host,"Raw original is outside the frozen roster")
            for name,digest in proof["member_sha256"].items():
                require(sha(original/name)==digest,"Original source differs from sealed transfer")
            for path in original.rglob("*"):
                if path.is_file():
                    require(not path.is_symlink() and path.resolve().is_relative_to(original.resolve()),
                            "Source path outside original archive")
                    files[path.relative_to(study).as_posix()]=path
        output=study/f"th07-original-{label}-{host}.zip"
        with ZipFile(output,"x",compression=ZIP_DEFLATED,compresslevel=4) as package:
            for name,path in sorted(files.items()):
                package.write(path,name)
        with ZipFile(output) as package:
            for name,path in files.items():
                with package.open(name) as archived, path.open("rb") as source:
                    require(file_digest(archived,"sha256").digest()==file_digest(source,"sha256").digest(),
                            "Archived original bytes differ")
        archive_receipts[host]=dict(name=output.name,sha256=sha(output),bytes=output.stat().st_size,files=len(files))
    write(study/"raw-release-digests.json",archive_receipts)
    print(json.dumps(archive_receipts),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study",type=Path)
    cli.add_argument("label")
    archive(**vars(cli.parse_args()))
