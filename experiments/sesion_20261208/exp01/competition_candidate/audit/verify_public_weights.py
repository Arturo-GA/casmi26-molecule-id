"""Compare re-packed Kaggle ICEBERG tensors to the author-linked msg_all ZIP."""

from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import torch

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / "official_msg_all.zip"


def main():
    torch.set_num_threads(2)
    checks = {}
    with ZipFile(OFFICIAL) as archive:
        for component, member in (("gen", "gen/best.ckpt"), ("inten", "inten_contr/best.ckpt")):
            blob = archive.read(member)
            source_path = BytesIO(blob)
            globals_used = torch.serialization.get_unsafe_globals_in_checkpoint(source_path)
            assert set(globals_used) <= {"pathlib.PosixPath"}, globals_used
            source_path.seek(0)
            # Read a serialized POSIX path on Windows without accepting arbitrary objects.
            with torch.serialization.safe_globals([(PurePosixPath, "pathlib.PosixPath")]):
                original = torch.load(source_path, map_location="cpu", weights_only=True)
            repacked_path = ROOT / "ckpt" / f"{component}.pt"
            repacked = torch.load(repacked_path, map_location="cpu", weights_only=True)
            src, pkg = original["state_dict"], repacked["state_dict"]
            assert src.keys() == pkg.keys()
            for key, tensor in src.items():
                other = pkg[key]
                assert tensor.dtype == other.dtype and tensor.shape == other.shape
                original_bytes = tensor.contiguous().reshape(-1).view(torch.uint8)
                package_bytes = other.contiguous().reshape(-1).view(torch.uint8)
                assert torch.equal(original_bytes, package_bytes), key
            assert original["hyper_parameters"] == repacked["hyper_parameters"]
            with repacked_path.open("rb") as handle:
                digest = file_digest(handle, "sha256").hexdigest()
            checks[component] = dict(source_member=member, source_sha256=sha256(blob).hexdigest(),
                                     kaggle_sha256=digest, tensors=len(src), elements=sum(x.numel() for x in src.values()),
                                     identical_weights=True, identical_hyper_parameters=True)
    with OFFICIAL.open("rb") as handle:
        archive_hash = file_digest(handle, "sha256").hexdigest()
    result = json.dumps(dict(authors_archive_sha256=archive_hash, components=checks), indent=2) + "\n"
    (ROOT / "public_weights_parity.json").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
