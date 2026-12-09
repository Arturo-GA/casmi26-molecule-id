"""Record the already-blinded FRIGID comparison inputs and official decoder configuration."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "exp11/pilot/msg-aug"
ARM_NAMES = ("real", "control")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    selection = json.loads((SOURCE / "freeze.json").read_bytes())
    ids = [r["mid"] for r in selection["query_list"]]
    formulas = [r["formula"] for r in selection["query_list"]]
    assert len(set(ids)) == len(ids) == 36
    for arm in ARM_NAMES:
        path = SOURCE / f"{arm}.npz"
        assert digest(path) == selection["arm_hashes"][arm]
        with np.load(path, allow_pickle=False) as data:
            assert data["molecule_id"].tolist() == ids and data["formula"].tolist() == formulas
            assert data["probabilities"].shape == (36, 4096) and np.isfinite(data["probabilities"]).all()
    bands = HERE / "upstream/density_calibration/mist_official/canonical_band.json"
    record = {"groups": selection["query_list"], "arm_hashes": selection["arm_hashes"],
              "selection_sha256": digest(SOURCE / "freeze.json"), "protocol_sha256": digest(HERE / "PROTOCOL.md"),
              "decoder_revision": "da4e73fccc4cfb80d26adbd1f5f5d55e5d2b414b", "band_sha256":digest(bands),
              "draws":128, "queries_per_panel":12}
    out = HERE / "inputs_frozen.json"
    if out.exists() and json.loads(out.read_bytes()) != record:
        raise ValueError("Input selection changed")
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(digest(out))


if __name__ == "__main__":
    main()
