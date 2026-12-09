"""Pin protocol, runtime, library index, checkpoints, and three blind inputs."""

from hashlib import file_digest
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INDEX = ROOT / "exp01/data/lotus_pos"
ICE = ROOT / "exp01/competition_candidate/audit"
PANELS = {"rypar": ROOT / "exp03/panel/blind", "ciead": ROOT / "exp03/panel/ciead/blind",
          "myco": ROOT / "exp07/myco_panel/blind"}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def main():
    target = HERE / "design_freeze.json"
    if target.exists():
        raise ValueError("Design already frozen")
    pos_manifest = ROOT / "exp01/competition_candidate/isdb_manifest.json"
    parity_path = ICE / "public_weights_parity.json"
    manifest = json.loads(pos_manifest.read_bytes())
    parity = json.loads(parity_path.read_bytes())
    files = [HERE / "PROTOCOL.md", Path(__file__).resolve(), *sorted((HERE / "runtime").glob("*.py")),
             pos_manifest, parity_path, ICE / "MANIFEST.json", ICE / "ice_runner.py"]
    for path in sorted(INDEX.iterdir()):
        if path.is_file() and path.name in {"mass.npy", "offset.npy", "mz.npy", "weight.npy",
                                            "identities.parquet", "complete.json"}:
            assert digest(path) == manifest["index_sha256"]["lotus_pos/" + path.name]
            files.append(path)
    for weight, part in (("gen", parity["components"]["gen"]), ("inten", parity["components"]["inten"])):
        path = ICE / "ckpt" / f"{weight}.pt"
        assert digest(path) == part["kaggle_sha256"]
        files.append(path)
    for folder in PANELS.values():
        blind = json.loads((folder / "blind_manifest.json").read_bytes())
        path = folder / "casmi_blind_panel.parquet"
        assert digest(path) == blind["sha256"]
        files.extend([path, folder / "blind_manifest.json"])
    target.write_text(json.dumps({str(path.relative_to(ROOT).as_posix()): digest(path) for path in files},
                                 indent=2) + "\n", encoding="utf-8")
    print(digest(target))


if __name__ == "__main__":
    main()
