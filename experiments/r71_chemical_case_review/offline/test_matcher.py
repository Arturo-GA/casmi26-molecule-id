"""Synthetic positive and counterfactuals from a new query, independent of R71 packets."""

from matcher import PROTON_DA, predict, product_tolerance


card = {"name": "synthetic", "smiles": "CCO", "metric_key": "synthetic",
        "exact_mass_da": 200.0, "products_mz_as_published": ["73.124", "125.2"]}
new = {"adduct": "[M+H]+", "ionization_mode": "positive", "precursor_mz": 200.0 + PROTON_DA,
       "ms2_mzs": [50., 73.125, 125.24], "ms2_normalized_intensities": [0.3, 0.07, 0.2]}
assert predict([new], [card])["name"] == "synthetic"
assert [product_tolerance(s) for s in ["73", "73.1", "73.12", "73.124"]] == [0.5, 0.06, 0.01, 0.003]
wrong_mass = dict(new, precursor_mz=new["precursor_mz"] + 0.003)
assert predict([wrong_mass], [card])["status"] == "abstain_none"
wrong_product = dict(new, ms2_mzs=[50., 73.13, 125.24])
assert predict([wrong_product], [card])["status"] == "abstain_none"
first_product_only = dict(new, ms2_mzs=[50., 73.125], ms2_normalized_intensities=[1, .2])
second_product_only = dict(new, ms2_mzs=[50., 125.24], ms2_normalized_intensities=[1, .2])
assert predict([first_product_only, second_product_only], [card])["status"] == "abstain_none"
threshold = dict(new, ms2_normalized_intensities=[1., .01, .2])
assert predict([threshold], [card])["status"] == "abstain_none"
assert predict([dict(new, adduct="[M+Na]+")], [card])["status"] == "abstain_none"
assert predict([dict(new, ionization_mode="negative")], [card])["status"] == "abstain_none"
assert predict([new], [card, dict(card, name="other", metric_key="other")])["status"] == "abstain_multiple"
print("PASS: new query, precision levels, altered mass, altered product, split spectra, strict 1%, adduct, polarity and ambiguity")
