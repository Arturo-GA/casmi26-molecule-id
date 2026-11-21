"""Check rank preservation, expected-utility arithmetic and equality of the prior intervention."""
from itertools import product
from datetime import datetime,timezone

import numpy as np
import pandas as pd

from common import CACHE,HERE,OLD_CACHE,PREV,R80_CACHE,read,save,sha
from experiment import choose
from policy import adaptive,apply_action,removable


def check():
    orig=[f"K{i}" for i in range(25)]
    for n in (1,7,24,25):
        for j in removable(orig[:n]):
            for k in range(1,j+1):
                out=apply_action(orig[:n],"NEW",(k,j))
                assert len(out)==min(25,n+1) and out[0]==orig[0] and out[k]=="NEW"
                assert [x for x in out if x!="NEW"]==[x for i,x in enumerate(orig[:n]) if i!=j]
    dup=orig[:24]+[orig[7]]
    assert removable(dup)==[24]
    p=np.linspace(.015,.003,26);p[-1]=.18
    a=adaptive(orig,"NEW",p,np.ones(26,bool),1.,3.)
    assert a is not None and a[1]>=10 and a[0]>=1
    options=[]
    for j in removable(orig):
        for k in range(1,j+1):
            out=apply_action(orig,"NEW",(k,j))
            old={key:1/(i+1) for i,key in enumerate(orig)}
            new={key:1/(i+1) for i,key in enumerate(out)}
            harm=sum(p[i]*(old[key]-new.get(key,0)) for i,key in enumerate(orig))
            options.append((p[-1]*new["NEW"]-3*harm,(k,j)))
    assert a==max(options)[1]
    pins=read(HERE/"list_lock.json")
    ls=read(CACHE/"panel_lists.json");assert sha(CACHE/"panel_lists.json")==pins["panel"]
    earlier=read(OLD_CACHE/"r84_catalog_development_actions.json")
    for q,old in earlier.items():
        r=ls[q];a=choose("r84",r,None,None)
        new=r["keys"][-1] if r["eligible"] else None
        assert apply_action(r["keys"][:r["n"]],new,a)==old["genuine"],q
    ref=pd.read_csv(CACHE/"reference_truth.csv")
    ex=pd.read_csv(R80_CACHE/"evaluation_only.csv",usecols=["scaffold"])
    assert set(ref.scaffold).isdisjoint(ex.scaffold) and ref.groupby("scaffold").split.nunique().eq(1).all()
    print("Contratos verificados para las 301 listas y particiones",flush=True)


if __name__=="__main__":
    check()
    path=HERE/"decision_freeze.json"
    if not path.exists():
        assert not (HERE/"results.json").exists() and not (R80_CACHE/"remote_v1/r80_blind_rankings.csv").exists()
        files=["PROTOCOL.txt","CONTROLES.txt","measurements.py","experiment.py","policy.py","v589.py","shortlists.py"]
        save(path,dict(files={f:sha(HERE/f) for f in files},utc=datetime.now(timezone.utc).isoformat(),
                       net=read(HERE/"net_receipt.json")["model_sha"],reference=sha(HERE/"references.json")))
