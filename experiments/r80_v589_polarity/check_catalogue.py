"""Cross-check the independent structures behind the R79 source flags."""
import json
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

from prepare import CACHE, EXP, HERE, PANEL, ROOT, save_json

sys.path.insert(0,str(EXP/"r79_v589_candidate_audit"))
from audit import identities, load_pool, mass_window
from metric_key import metric_key


def main():
    panel = pd.read_csv(PANEL, usecols=["identidad","masa_observada_e01","fuente_coconut","anotacion_cid"])
    reps = pd.read_parquet(EXP/"r35_open_retrieval/catalogue/representations.parquet", columns=["source","key"])
    coconut = set(reps.loc[(reps.source & 2)!=0,"key"])
    _, key = identities()
    pool = load_pool()
    dest = CACHE/"pubchem"
    dest.mkdir(exist_ok=True)
    wanted, retrieved = {}, {}
    for t in panel.itertuples(index=False):
        if t.fuente_coconut and t.identidad in coconut:
            continue
        if t.anotacion_cid:
            rows = mass_window(pool, t.masa_observada_e01)
            hit = rows[rows.smiles.map(key).eq(t.identidad) & rows.pubchem_cid.gt(0)]
            assert len(hit)
            wanted[t.identidad] = sorted(set(hit.pubchem_cid.astype(int)))
    cids = sorted({cid for group in wanted.values() for cid in group})
    for start in range(0,len(cids),40):
        batch = cids[start:start+40]
        file = dest/f"cid_{start}.json"
        url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/"+",".join(map(str,batch))+"/property/ConnectivitySMILES,InChIKey/JSON"
        if not file.is_file():
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            save_json(file, dict(source=url, utc=datetime.now(timezone.utc).isoformat(), data=response.json()))
            time.sleep(.3)
        packet = json.loads(file.read_bytes())
        assert packet["source"] == url
        rows = packet["data"]["PropertyTable"]["Properties"]
        assert {r["CID"] for r in rows} == set(batch)
        for r in rows:
            retrieved[r["CID"]] = metric_key(r["ConnectivitySMILES"])
    backed = set(panel.loc[panel.fuente_coconut & panel.identidad.isin(coconut),"identidad"])
    verified = {k for k,v in wanted.items() if any(retrieved[c]==k for c in v)}
    unresolved = set(panel.identidad)-backed-verified
    summary = dict(coconut_exact=len(backed), pubchem_exact_additional=len(verified),
                   independent_exact_total=len(backed|verified), total=len(panel),
                   without_exact_evidence=len(unresolved), cid_disagreements=sorted(set(wanted)-verified),
                   frozen_unaccredited=sorted(panel.loc[~(panel.fuente_coconut|panel.anotacion_cid),"identidad"]),
                   unresolved=sorted(unresolved), updated_mask=False)
    save_json(HERE/"catalogue_check.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
