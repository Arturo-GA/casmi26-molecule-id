"""Exp83: wider MycoMSBase timsTOF panel.

Same source as Exp07 (MycoMSBase 2026.06.1, Bruker timsTOF, MetaboScape export) but without the
institutional/date/fungal-isolation filters, so records from the MSP conversion batch and records
whose isolation DOI could not be corroborated also enter. Only positive MS2 [M+H]+ records with a
deposited InChIKey that matches the deposited SMILES connectivity are kept (build.py supports only
[M+H]+ / [M-H]-). Train, reference and earlier-panel exclusion is done afterwards by exp03/panel/build.py.
"""
import json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "exp03" / "panel"))
from build import structure  # noqa: E402
from rdkit import rdBase  # noqa: E402

rdBase.DisableLog("rdApp.warning")
records = json.loads((ROOT / "exp07/raw/myco_records.json").read_text(encoding="utf-8"))
counts, out = Counter(), []
for record in sorted(records, key=lambda r: r["accession"]):
    counts["source_records"] += 1
    if record.get("deprecated"):
        counts["deprecated"] += 1; continue
    ms = record["acquisition"]["mass_spectrometry"]
    focus = {v["subtag"]: v["value"] for v in record["mass_spectrometry"]["focused_ion"]}
    if ms["ms_type"] != "MS2" or ms["ion_mode"] != "POSITIVE" or focus.get("PRECURSOR_TYPE") != "[M+H]+":
        counts["outside_protonated_positive_ms2"] += 1; continue
    compound = record["compound"]
    published = next((l["identifier"] for l in compound["link"] if l["database"] == "INCHIKEY"), "")
    raw, key, _, _ = structure(compound["smiles"])
    if not key or not published or raw[:14] != published[:14]:
        counts["no_concordant_structure"] += 1; continue
    peaks = record["peak"]["peak"]["values"]
    ce = next((i["value"] for i in ms["subtags"] if i["subtag"] == "COLLISION_ENERGY"), None)
    out.append(dict(smiles=compound["smiles"], adduct="[M+H]+", precursor=float(focus["PRECURSOR_M/Z"]),
                    mz=[p["mz"] for p in peaks], intensity=[p["intensity"] for p in peaks],
                    source_id=record["accession"], name=compound["names"][0],
                    origin=(record.get("species") or {}).get("name"), inchikey=published,
                    instrument=record["acquisition"]["instrument"], collision_energy=ce))
    counts["kept"] += 1
dest = Path(__file__).with_name("myco_ext_screened.jsonl")
dest.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
print(dict(counts))
