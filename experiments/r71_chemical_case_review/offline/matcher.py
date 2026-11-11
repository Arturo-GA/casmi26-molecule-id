"""Match library cards using positive singly protonated precursors and reported MS2 ions."""

import json
import math


PROTON_DA = 1.007276466621
MASS_PPM = 10
MIN_RELATIVE_INTENSITY = 0.01
TOLERANCE_BY_DECIMALS = {0: 0.5, 1: 0.06, 2: 0.01, 3: 0.003}


def product_tolerance(published_value):
    digits = len(published_value.partition(".")[2])
    return TOLERANCE_BY_DECIMALS[digits]


def spectrum_evidence(card, spectrum, index):
    if spectrum["adduct"] != "[M+H]+" or spectrum["ionization_mode"] != "positive":
        return None
    measured_neutral = float(spectrum["precursor_mz"]) - PROTON_DA
    error_ppm = 1e6 * (measured_neutral - card["exact_mass_da"]) / card["exact_mass_da"]
    if not math.isfinite(error_ppm) or abs(error_ppm) > MASS_PPM:
        return None
    mzs = spectrum["ms2_mzs"]
    intensities = spectrum["ms2_normalized_intensities"]
    if len(mzs) != len(intensities):
        raise ValueError("MS2 arrays have different lengths")
    peaks = [(float(mz), float(value)) for mz, value in zip(mzs, intensities)
             if math.isfinite(mz) and math.isfinite(value) and mz > 0 and value > 0]
    if not peaks:
        return None
    maximum = max(value for _, value in peaks)
    observed = []
    for published in card["products_mz_as_published"]:
        target = float(published)
        tol = product_tolerance(published)
        candidates = [(abs(mz - target), -value, mz) for mz, value in peaks
                      if abs(mz - target) <= tol and value > MIN_RELATIVE_INTENSITY * maximum]
        if not candidates:
            return None
        _, negative_value, mz = min(candidates)
        observed.append({"published_mz": published, "observed_mz": mz,
                         "tolerance_da": tol, "relative_intensity": -negative_value / maximum})
    return {"spectrum_index": index, "precursor_mz": spectrum["precursor_mz"],
            "precursor_error_ppm": error_ppm, "products": observed}


def predict(spectra, cards):
    matches = []
    for card in cards:
        spectra_with_evidence = []
        for index, spectrum in enumerate(spectra):
            evidence = spectrum_evidence(card, spectrum, index)
            if evidence is not None:
                spectra_with_evidence.append(evidence)
        if spectra_with_evidence:
            matches.append({"name": card["name"], "smiles": card["smiles"],
                            "key": card["metric_key"], "spectra": spectra_with_evidence})
    if len(matches) == 1:
        return {"status": "matched", **matches[0]}
    status = "abstain_multiple" if matches else "abstain_none"
    return {"status": status, "name": None, "smiles": None, "key": None, "spectra": []}


def main():
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="JSON object containing an array named spectra")
    parser.add_argument("--cards", type=Path, default=Path(__file__).with_name("cards.json"))
    args = parser.parse_args()
    result = predict(json.loads(args.input.read_bytes())["spectra"],
                     json.loads(args.cards.read_bytes())["cards"])
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
