"""Recover the exact recorded spectra used in the published smoke and historical R78."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import zlib

import pandas as pd
import pyarrow.parquet as pq

from retrieve import REPO

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"baseline"
DATA = ROOT/"exp01"/"data"


def export(spectra, manifest, name):
    labels = manifest.drop_duplicates("query_id").set_index("query_id")
    spectra = spectra[spectra.molecule_id.isin(labels.index)]
    smiles = pq.read_table(REPO/"data/train.parquet",columns=["inchikey14","normalized_smiles"],
        filters=[("inchikey14","in",list(labels.query_raw_key.unique()))]).to_pandas().drop_duplicates()
    sys.path.insert(0,str(REPO/"tools"))
    from metric_key import metric_key
    smiles["query_metric_key"] = smiles.normalized_smiles.map(metric_key)
    labels = labels.reset_index().merge(smiles.rename(columns={"inchikey14":"query_raw_key"}),
        on=["query_raw_key","query_metric_key"]).drop_duplicates("query_id").set_index("query_id")
    assert set(spectra.molecule_id) == set(labels.index)
    out = DATA/f"{name}.jsonl"
    with out.open("w",encoding="utf-8") as file:
        for row in spectra.itertuples(index=False):
            file.write(json.dumps(dict(smiles=labels.loc[row.molecule_id,"normalized_smiles"],
                adduct=row.adduct,precursor=row.precursor_mz,mz=row.ms2_mzs.tolist(),
                intensity=row.ms2_normalized_intensities.tolist(),source_id=row.spectrum_id))+"\n")
    print(name,len(spectra),len(labels))


def main():
    # Parse only a string literal. No downloaded program is executed.
    source = BASE/"r78_v589/casmi26-r78-v589-frozen-analogs.py"
    with source.open(encoding="utf-8-sig") as file:
        lhs, literal = file.readline().split("=",1)
    assert lhs.strip()=="PACK"
    payload = json.loads(zlib.decompress(base64.b64decode(ast.literal_eval(literal))))
    data = base64.b64decode(payload["data"]["query"])
    assert hashlib.sha256(data).hexdigest()=="59ebdf115e29e56b23fd509cb824534e45800629c8066dbdc2feacb7f8e09fbc"
    export(pq.read_table(io.BytesIO(data)).to_pandas(),pd.read_csv(BASE/"r78_v589/shortlist_join.csv"),"r78")
    export(pd.read_parquet(REPO/"data/test.parquet"),pd.read_csv(BASE/"visible_smoke_top25.csv"),"smoke")

def export_r10():
    folder = BASE / "historical_r10_inputs"
    manifest = json.loads((folder / "panel_manifest.json").read_text(encoding="utf-8"))
    for name in ("labels.json", "queries.parquet"):
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == manifest["files"][name]
    labels = pd.DataFrame(json.loads((folder / "labels.json").read_text(encoding="utf-8"))).set_index("molecule_id")
    scans = pd.read_parquet(folder / "queries.parquet")
    assert len(labels) == 512 and set(scans.molecule_id) == set(labels.index)
    with (DATA / "r10.jsonl").open("w", encoding="utf-8") as output:
        for row in scans.itertuples(index=False):
            output.write(json.dumps(dict(smiles=labels.loc[row.molecule_id, "smiles"], adduct=row.adduct,
                precursor=row.precursor_mz, mz=row.ms2_mzs.tolist(),
                intensity=row.ms2_normalized_intensities.tolist(), source_id=row.spectrum_id)) + "\n")
    print("r10",len(scans),len(labels))

if __name__=="__main__":
    if sys.argv[1:] == ["--r61"]:
        folder = BASE / "historical_r61_inputs"
        manifest = pd.read_csv(folder / "query_train_join.csv").rename(columns={"truth_metric_key": "query_metric_key"})
        export(pd.read_parquet(folder / "queries.parquet"), manifest, "r61")
    elif sys.argv[1:] == ["--r10"]:
        export_r10()
    else:
        main()
