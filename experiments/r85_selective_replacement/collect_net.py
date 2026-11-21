import time
import requests
from kaggle.api.kaggle_api_extended import KaggleApi

from common import CACHE,HERE,read,save,sha
from follow import ACTIVE, download, status


def fetch():
    meta=read(HERE/"net_build.json")
    api=KaggleApi()
    api.authenticate()
    while True:
        try:
            phase,detail=status(api,meta["ref"])
            if phase=="COMPLETE":
                break
            if phase not in ACTIVE:
                raise RuntimeError((phase,detail))
        except requests.RequestException:
            pass
        time.sleep(40)
    for name in ("r85_receipt.json","r85_model.npz"):
        for attempt in range(5):
            try:
                download(api,meta["ref"],1,name,CACHE/name)
                break
            except requests.RequestException:
                if attempt==4: raise
                time.sleep(8)
    r=read(CACHE/"r85_receipt.json")
    assert all(r[a]==meta[b] for a,b in [("protocol","protocol"),("features","features"),("trainer","trainer"),("roster","plan"),("source","train")])
    assert sha(CACHE/"r85_model.npz")==r["model_sha"]
    save(HERE/"net_receipt.json",r)
    print(r["device"],r["fit"],r["validation"],r["seconds"],flush=True)


if __name__=="__main__":
    fetch()
