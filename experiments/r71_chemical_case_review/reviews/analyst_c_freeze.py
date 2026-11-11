"""Validate the analyst's existing choices against blind packets and freeze once."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


reviews = Path(__file__).resolve().parent
packets = reviews.parent / "packets"
sys.path.insert(0, str(reviews.parents[2]))
from tools.metric_key import metric_key


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


choices_path = reviews / "analyst_c_choices.json"
receipt_path = reviews / "analyst_c_FREEZE.json"
assert not receipt_path.exists(), "The choices were already frozen."
doc = read(choices_path)
assert [r["case_id"] for r in doc["records"]] == [f"A{n:02}" for n in range(26, 41)]
lookup_path = reviews / "analyst_c_external_validations.json"
lookups = {r["case_id"]: r for r in read(lookup_path)}
hashes = {}
external = []
for record in doc["records"]:
    case = record["case_id"]
    query_path = packets / (case + ".json")
    full_path = packets / (case + "_spectra_full.json")
    hashes[query_path.name] = digest(query_path)
    hashes[full_path.name] = digest(full_path)
    packet = read(query_path)
    by_id = {c["candidate_id"]: c for c in packet["candidates"]}
    neutral = packet["mass_inference"]["neutral_mass_median_from_observed_precursor_da"]
    by_key = {}
    for cid, candidate in by_id.items():
        by_key.setdefault(metric_key(candidate["smiles"]), []).append(cid)
    seen = set()
    assert len(record["top3"]) == 3
    for choice in record["top3"]:
        cid = choice.get("candidate_id")
        smiles = by_id[cid]["smiles"] if cid else choice["smiles"]
        mol = Chem.MolFromSmiles(smiles)
        key = metric_key(smiles)
        assert mol is not None and key and key not in seen
        seen.add(key)
        mass = Descriptors.ExactMolWt(mol)
        error_ppm = 1e6 * (mass - neutral) / neutral
        assert abs(error_ppm) < 10, (case, key, error_ppm)
        choice["validated_smiles"] = smiles
        choice["metric_key"] = key
        choice["formula_from_structure"] = rdMolDescriptors.CalcMolFormula(mol)
        choice["neutral_exact_mass_da"] = round(mass, 8)
        choice["mass_error_ppm"] = round(error_ppm, 4)
        choice["packet_matches_by_official_key"] = by_key.get(key, [])
        if not cid:
            external.append([case, key, choice["packet_matches_by_official_key"]])
    if case in lookups:
        lookup = lookups[case]
        record["external_sources"].append({
            "query": lookup["manually_proposed_name"] + " ConnectivitySMILES ExactMass",
            "url": lookup["url"],
            "contribution": "Estructura pública para contrastar la hipótesis con candidatas por la clave oficial y verificar fórmula y masa.",
            "response_sha256": lookup["response_sha256"],
        })

choices_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
receipt = {
    "frozen_utc": datetime.now(timezone.utc).isoformat(),
    "choices_filename": choices_path.name,
    "choices_sha256": digest(choices_path),
    "records": len(doc["records"]),
    "ordered_choices": sum(len(r["top3"]) for r in doc["records"]),
    "external_choices_and_existing_packet_key_matches": external,
    "input_sha256": hashes,
    "reference_sha256": {path.name: digest(path) for path in [
        lookup_path,
        reviews / "analyst_c_external_metric_matches.json",
        reviews / "analyst_c_pilocarpine_pubchem.json",
    ]},
    "truth_accessed_by_this_analyst": False,
}
with receipt_path.open("x", encoding="utf-8") as stream:
    json.dump(receipt, stream, ensure_ascii=False, indent=2)
print(json.dumps({k: receipt[k] for k in ("choices_sha256", "frozen_utc", "records", "ordered_choices", "external_choices_and_existing_packet_key_matches")}))
