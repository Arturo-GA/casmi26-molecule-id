"""Test local scaling on natural products absent from the donor training cohort."""
from hashlib import blake2b
import json
from pathlib import Path

import numpy as np
import pandas as pd

from specificity import HERE, ROOT, EXP, bank_for, choose, make_donors, values
from cohort import PROTON, digest, read
from fragment_features import observation, profile
from heldout import load_original_bank, load_truth_profiles
from train import metrics


def run():
    assert read(HERE/"results.json")["eligible"]
    bench=ROOT/"exp57/isomer_candidates.json"
    assert digest(bench)==read(ROOT/"exp57/isomer_freeze.json")["selection"]
    arrays, bank_sha=load_original_bank(bench,subset=True)
    profiles, truth_digest=load_truth_profiles()
    challenge=read(bench)
    src=pd.read_parquet(ROOT/"exp57/training_spectra.parquet").query("ingest_lib=='enveda-np-examples'")
    train=pd.read_parquet(EXP/"spectra.parquet")
    raw_groups=read(EXP/"groups.json")
    scan={i:observation(r) for i,r in zip(train.index,train.itertuples(index=False))}
    donors=make_donors([dict(raw=c["raw"],formula=f,views=[scan[i] for i in c["rows"] if scan[i] is not None])
                       for f,g in raw_groups.items() for c in g["candidates"]])
    assert set(src.inchikey14).isdisjoint(d[1] for d in donors)
    output=[]
    for mid,g in src.groupby("inchikey14"):
        q=challenge[mid]
        if not q["candidates"]:
            continue
        m=q["mass"]
        target=m+PROTON
        pr=[profile(profiles[q["truth_smiles"]],m)]
        for idx in q["candidates"].values():
            start,stop=arrays["offset"][idx:idx+2]
            assert arrays["attempted"][idx] and stop>start
            pr.append((np.asarray(arrays["mz_centi"][start:stop],dtype=float)/100, np.asarray(arrays["weights"][start:stop])))
        assert pr[0] is not None
        measured=[observation(r) for r in g.itertuples() if abs(r.precursor_mz-target)<=max(.02,m*25e-6)]
        measured=[r for r in measured if r is not None]
        if not measured:
            continue
        bank=bank_for(pr)
        native=values(bank,measured)
        adj=choose(bank,donors,target,q["formula"])
        shift=1+int.from_bytes(blake2b(("63:"+mid).encode(),digest_size=4).digest(),"big")%(len(adj)-1)
        arms=dict(native=native,adapted=2*native-adj,shuffled=2*native-np.roll(adj,shift))
        ranks={a:int(np.sum(s>=s[0]-1e-12)) for a,s in arms.items()}
        output.append(dict(raw=mid,formula=q["formula"],scaffold=q["scaffold"],candidates=len(pr),ranks=ranks))
    assert len(output)==sum(bool(g["candidates"]) for g in challenge.values())
    summary=metrics(output,"scaffold")
    arms=summary["arms"]
    report=dict(code=digest(Path(__file__)), recipe=digest(HERE/"specificity.py"), snapshots=digest(bench),
                bank=bank_sha, truth_profiles=truth_digest, summary=summary, rows=output,
                transfer=arms["adapted"]["mrr"]>max(arms[a]["mrr"] for a in ("native","shuffled")))
    (HERE/"heldout.json").write_text(json.dumps(report),encoding="utf8")
    print(summary, "external_transfer",report["transfer"],flush=True)


if __name__=="__main__":
    run()
