"""Restore extra acquired ion species of already locked Rypar standards."""
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import Descriptors

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"exp03/panel"))
from build import input_scans
from check_train_overlap import metric_key

WATER=18.010564684
PROTON=1.007276466621
EXTRA={"[M-H2O+H]+":PROTON-WATER,"[M+NH4]+":18.033825553,"[M-H2O-H]-":-PROTON-WATER}


def sha(path):
    with path.open("rb") as h: return file_digest(h,"sha256").hexdigest()


@lru_cache(None)
def label_info(smiles):
    mol=Chem.MolFromSmiles(smiles)
    return metric_key(smiles),Chem.MolToInchiKey(mol)[:14],Descriptors.ExactMolWt(mol)


def run():
    panel=ROOT/"exp03/panel"
    original=panel/"blind/casmi_blind_panel.parquet"
    tab=pq.read_table(original)
    assert sha(original)==json.loads((original.parent/"blind_manifest.json").read_bytes())["sha256"]
    labels={r["truth_metric_key"]:r["molecule_id"] for r in json.loads((panel/"labels.json").read_bytes())}
    groups=defaultdict(list)
    for scan,meta in input_scans("rypar"):
        ad=scan["adduct"]
        if ad not in EXTRA: continue
        key,raw,mass=label_info(scan["smiles"])
        if key not in labels or (meta.get("inchikey") not in (None,"N/A") and meta["inchikey"][:14]!=raw): continue
        prec=float(scan["precursor"])
        if abs(prec/(mass+EXTRA[ad])-1)>50e-6: continue
        mz,it=np.asarray(scan["mz"]),np.asarray(scan["intensity"])
        good=(mz>0)&(it>0)&np.isfinite(mz)&np.isfinite(it)
        mz,it=mz[good],it[good]
        if not np.any(mz<prec-1.5): continue
        groups[labels[key],ad].append((scan["source_id"],meta,prec,mz,it))
    rows=tab.to_pylist()
    choices={}
    for (mid,ad),items in sorted(groups.items()):
        entry,meta,prec,mz,it=min(items,key=lambda s:s[0])
        specid=mid+"_EX"+str(sorted(EXTRA).index(ad)+1)
        new=dict(molecule_id=mid,spectrum_id=specid,adduct=ad,precursor_mz=prec,instrument_type=meta["instrument"],
                 ionization_mode="positive" if ad.endswith("+") else "negative",ms2_mzs=mz.tolist(),base_peak_intensity=float(it.max()),
                 ms2_normalized_intensities=(it/it.max()).tolist(),collision_energy_orig=meta.get("collision_energy"),
                 collision_energy_ev=None,collision_energy_orig_units=None)
        assert set(new)==set(tab.column_names)
        rows.append(new)
        choices[specid]=dict(source_accession=entry,eligible_acquisitions=len(items),adduct=ad)
    out=HERE/"rypar_expanded.parquet"
    pq.write_table(pa.Table.from_pylist(rows,schema=tab.schema),out,compression="zstd")
    assert pq.read_table(out).slice(0,len(tab)).equals(tab)
    record=dict(protocol=sha(HERE/"PROTOCOL.md"),code=sha(Path(__file__)),original=sha(original),data=sha(out),
                input_archive=sha(panel/"raw/rypar.mgf"),original_scans=len(tab),expanded_scans=len(rows),
                molecules_with_extra=len({mid for mid,_ in groups}),added=Counter(ad for mid,ad in groups),choices=choices)
    (HERE/"expanded_manifest.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    print(record["original_scans"],record["expanded_scans"],record["added"],flush=True)


if __name__=="__main__":
    run()
