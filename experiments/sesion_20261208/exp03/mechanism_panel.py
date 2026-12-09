"""Create an identity-masked NIHNP mechanism control, separate from the prospective panel."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from evaluate_rescues import REPO

HERE = Path(__file__).resolve().parent
EXTERNAL = HERE.parent / "external"
O_HEX = Chem.MolFromSmarts("[O;X2;r6]1[C;X4;r6]([O;X2;H0;!R][#6])[C;X4;r6]([O;H1])[C;X4;r6]([O;H1])[C;X4;r6]([O;H1])[C;X4;r6]1[CH2][O;H1]")
assert O_HEX is not None


def digest(s):
    return sha256(("exp03-NIHNP-control-v1|" + s).encode()).hexdigest()


@lru_cache(maxsize=None)
def info(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol)[:14], Descriptors.ExactMolWt(mol), mol.HasSubstructMatch(O_HEX)


def main():
    RDLogger.DisableLog("rdApp.*")
    membership = pd.read_parquet(EXTERNAL / "train_overlap.parquet").set_index("query_raw_key")
    groups = defaultdict(list)
    metadata = {}
    for line in (EXTERNAL / "nihnp_ms2.jsonl").open(encoding="utf-8"):
        scan = json.loads(line)
        if scan["adduct"] not in {"[M+H]+","[M-H]-"} or len(scan["mz"]) < 5:
            continue
        raw, mass, motif = info(scan["smiles"])
        label = membership.loc[raw]
        if not label.in_train_metric:
            continue
        truth = label.truth_metric_key
        metadata[truth] = (raw,mass,motif)
        groups[truth].append(scan)
    positive = sorted((k for k,m in metadata.items() if m[2]),key=digest)[:32]
    controls = {k for k,m in metadata.items() if not m[2]}
    selected = []
    for k in positive:
        selected.append((k,"O-hexoside"))
        adducts = {r["adduct"] for r in groups[k]}
        candidates = [c for c in controls if adducts == {r["adduct"] for r in groups[c]}]
        if not candidates:
            candidates = list(controls)
        chosen = min(candidates,key=lambda c:(abs(metadata[c][1]-metadata[k][1]),digest(c)))
        controls.remove(chosen)
        selected.append((chosen,"without_O_hexoside_motif"))
    spectra, labels = [], []
    for truth, category in selected:
        qid = "C_" + digest("anon|" + truth)[:16]
        raw = metadata[truth][0]
        labels.append(dict(molecule_id=qid,truth_metric_key=truth,query_raw_key=raw,
                           family=category,truth_smiles=groups[truth][0]["smiles"]))
        for i,r in enumerate(groups[truth],1):
            intensity = np.array(r["intensity"],dtype=float)
            spectra.append(dict(molecule_id=qid,spectrum_id=qid+"_"+str(i),adduct=r["adduct"],
                precursor_mz=r["precursor"],ionization_mode="positive" if r["adduct"]=="[M+H]+" else "negative",
                instrument_type="Orbitrap",ms2_mzs=r["mz"],ms2_normalized_intensities=(intensity/intensity.max()).tolist(),
                base_peak_intensity=float(intensity.max()),collision_energy_ev=[],collision_energy_orig=None,
                collision_energy_orig_units=None))
    out = HERE / "mechanism"
    out.mkdir(exist_ok=True)
    schema = pq.read_schema(REPO / "data/test.parquet").remove_metadata()
    pq.write_table(pa.Table.from_pylist(spectra,schema=schema),out / "blind.parquet")
    pd.DataFrame(labels).to_csv(out / "labels.csv",index=False)
    labelkeys = {r["truth_metric_key"] for r in labels}
    masks = set(membership.index[membership.truth_metric_key.isin(labelkeys)]) | labelkeys
    (out / "mask.txt").write_text("\n".join(sorted(masks))+"\n",encoding="utf-8")
    manifest = dict(source="NIHNP measured single-stage MS2",in_training=True,
        total_O_hexosides=sum(m[2] for m in metadata.values()),eligible_identities=len(metadata),
        selected_per_family=len(positive),spectra=len(spectra),n_mask_keys=len(masks),
        mask_definition="query metric and known raw aliases, excluded from experimental reference search",
        data_sha256=sha256((out/"blind.parquet").read_bytes()).hexdigest())
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
