"""Apply one frozen ruleset to query spectra, keeping packet identifiers outside predict()."""

import hashlib
import json
from pathlib import Path
from matcher import predict


HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply():
    freeze = json.loads((HERE / "FREEZE.json").read_bytes())
    assert all(digest(HERE / name) == expected for name, expected in freeze["files"].items())
    cards = json.loads((HERE / "cards.json").read_bytes())["cards"]
    inputs = sorted((HERE.parent / "packets").glob("A[0-9][0-9]_spectra_full.json"))
    assert len(inputs) == 40
    fields = ("adduct", "ionization_mode", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities")
    rows = []
    count = 0
    for path in inputs:
        spectra = [{field: item[field] for field in fields}
                   for item in json.loads(path.read_bytes())["spectra"]]
        count += len(spectra)
        rows.append({"case_id": path.name.split("_")[0], "query_sha256": digest(path),
                     "result": predict(spectra, cards)})
    file = HERE / "predictions.json"
    output = {"freeze_sha256": digest(HERE / "FREEZE.json"), "queries": len(rows), "spectra": count,
              "source": "Only observed precursor, adduct, polarity and MS2 arrays supplied to predict",
              "rows": rows}
    if file.exists():
        assert json.loads(file.read_bytes()) == output
    else:
        file.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print("Prediction SHA256:", digest(file), "queries:", len(rows), "spectra:", count)


if __name__ == "__main__":
    apply()
