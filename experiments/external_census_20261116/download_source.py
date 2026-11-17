"""Download the fixed public release; never execute or unpack archive code."""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
URL = "https://zenodo.org/records/24082491/files/MassBank/MassBank-data-2026.11.zip?download=1"
EXPECTED_SIZE = 249795019
EXPECTED_MD5 = "d82fe03140b1d86f1cddf59577ef5bad"
TARGET = ROOT / "data/external/massbank202611_census/MassBank-data-2026.11.zip"


def main():
    receipt = HERE / "source_metadata.json"
    if TARGET.exists():
        digest = hashlib.md5()
        with TARGET.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        assert TARGET.stat().st_size == EXPECTED_SIZE and digest.hexdigest() == EXPECTED_MD5
        print("Existing public archive matches publisher checksum; preserved without downloading")
        return
    if receipt.exists():
        raise FileExistsError("Receipt exists without archive: reconcile before a new download")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    partial = TARGET.with_suffix(TARGET.suffix + ".partial")
    if partial.exists():
        raise FileExistsError("Partial archive exists: reconcile before retrying")
    start = time.monotonic()
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    size = 0
    with urllib.request.urlopen(URL, timeout=40) as response, partial.open("xb") as stream:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            size += len(chunk)
            if size > 400_000_000 or time.monotonic() - start > 600:
                raise RuntimeError("Download size/time cap exceeded")
            md5.update(chunk)
            sha256.update(chunk)
            stream.write(chunk)
    assert size == EXPECTED_SIZE and md5.hexdigest() == EXPECTED_MD5
    partial.rename(TARGET)
    value = {"source_record": "https://zenodo.org/records/24082491", "release": "2026.11",
             "published_date": "2026-11-09", "download_url": URL,
             "archive_local": str(TARGET.relative_to(ROOT)), "bytes": size,
             "md5": md5.hexdigest(), "sha256": sha256.hexdigest(),
             "publisher_md5_verified": True, "download_seconds": time.monotonic() - start,
             "role": "curation_census_only_not_training_or_reference"}
    receipt.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"bytes": size, "checksum_verified": True}))


if __name__ == "__main__":
    main()
