"""Verify the official FRIGID archive and extract only the DLM decoder."""

import argparse
import json
from pathlib import Path
from shutil import copyfileobj
import tarfile

from common import HERE, digest

BYTES = 2614091122
MD5 = "5a663a3000664ded0cc62fc5a4ca39e0"
RELEASE = "https://zenodo.org/records/23543494/files/frigid_pretrained_checkpoints.tar.gz"
MEMBER = "frigid_pretrained_checkpoints/DLM.ckpt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    archive = args.archive
    if archive.stat().st_size != BYTES or digest(archive, "md5") != MD5:
        raise ValueError("FRIGID release download incomplete or not the known Zenodo archive")
    checkpoint = HERE / "DLM.ckpt"
    if checkpoint.exists():
        raise ValueError("Checkpoint already extracted")
    print("FRIGID release verified. Scanning tar members.", flush=True)
    temporary = HERE / "DLM.ckpt.partial"
    inventory = []
    count = 0
    with tarfile.open(archive, "r|gz", bufsize=1024 * 1024) as store:
        for member in store:
            name = member.name.removeprefix("./")
            inventory.append(dict(name=name, size=member.size, regular=member.isreg()))
            if name != MEMBER:
                continue
            assert member.isreg() and not count
            with store.extractfile(member) as source, temporary.open("wb") as f:
                copyfileobj(source, f, 4 * 1024 * 1024)
            assert temporary.stat().st_size == member.size
            count += 1
            print(f"Read {member.size:,} decoder bytes", flush=True)
    assert count == 1
    temporary.replace(checkpoint)
    report = dict(source=RELEASE, archive_bytes=BYTES, archive_md5=MD5, member=MEMBER,
                  checkpoint_bytes=checkpoint.stat().st_size, checkpoint_sha256=digest(checkpoint),
                  inventory=inventory)
    (HERE / "release_receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
