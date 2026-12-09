"""Conditional C9 evidence on protonated and dehydrated positive precursors."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"exp46"))
from infer import get_windows,PROTON,H,key,join,sha,PANELS
sys.path.insert(0,str(ROOT/"exp37"))
from shortlist import encoded

WATER=18.010564684
DEHYD="[M-H2O+H]+"
ION="[M+H]+"
HYDROXY=Chem.MolFromSmarts("[1#0]-[CH2]-[C;X4](-[O;H1])")


def scans(table):
    out={}
    for mid,g in table.groupby("molecule_id"):
        groups={}
        for r in g.itertuples(index=False):
            if r.adduct not in (ION,DEHYD): continue
            m,y=np.asarray(r.ms2_mzs),np.asarray(r.ms2_normalized_intensities)
            take=(y>=.5)&(m<r.precursor_mz-1.5)&(m>0)
            groups.setdefault(r.adduct,[]).append((r.precursor_mz,np.sort(m[take])))
        out[mid]=groups
    return out


def carries(peaks,target):
    tol=max(.003,target*1e-5)
    return peaks.searchsorted(target+tol,side="right")>peaks.searchsorted(target-tol)


@lru_cache(40000)
def graph(a,b):
    s,inds=encoded(a,b)
    return s,key(s),inds


def run():
    lib=json.loads((ROOT/"exp46/library.json").read_bytes())
    lookup=get_windows(lib)
    oh=[Chem.MolFromSmiles(chain).HasSubstructMatch(HYDROXY) for chain,_,_ in lib["chains"]]
    poscols=["molecule_id","metric_key","fz_native","fz_expanded"]
    fz_path=HERE/"full1/scores.parquet"
    ry=pd.read_parquet(fz_path,columns=poscols).set_index(poscols[:2])
    if not ry.index.is_unique: raise ValueError("Nonunique score rows")
    manifest=dict(protocol=sha(HERE/"PROTOCOL.md"),code=sha(Path(__file__)),catalogue=sha(ROOT/"exp46/library.json"),
                  rypar_full1=sha(fz_path),panels={})
    for panel,(src,_) in PANELS.items():
        native=ROOT/src/"blind/casmi_blind_panel.parquet"
        data=HERE/"rypar_expanded.parquet" if panel=="rypar" else native
        if panel=="rypar": assert sha(data)==json.loads((HERE/"expanded_manifest.json").read_bytes())["data"]
        prepared=scans(pd.read_parquet(data))
        orig=scans(pd.read_parquet(native))
        source=json.loads((ROOT/"exp46"/f"{panel}_blind.json").read_bytes())
        fz=np.load(ROOT/"exp37"/f"{panel}_logits.npz")
        vec=dict(zip(fz["ids"],fz["values"],strict=True))
        outputs={}
        for mid,g in prepared.items():
            mass=source[mid]["mass"]
            pairs=lookup(mass)
            arm_scores={n:{} for n in ("primary","native","donor","core_loss","fp_only")}
            donors={}
            for ad in g:
                choices=[m for m,og in prepared.items() if m!=mid and ad in og and source[m]["mass"]]
                if choices:
                    donors[ad]=min(choices,key=lambda m:(abs(source[m]["mass"]-mass),m))
            @lru_cache(None)
            def supports(j,source_type):
                radical=lib["chains"][j][1]
                selected=orig[mid] if source_type=="native" else g
                for ad,rows in selected.items():
                    if ad==DEHYD and not oh[j]: continue
                    if source_type=="donor":
                        if ad not in donors: continue
                        rows=prepared[donors[ad]][ad]
                    for precursor,peaks in rows:
                        loss=radical-(12+H)
                        if ad==DEHYD and source_type!="core_loss": loss-=WATER
                        if carries(peaks,precursor-loss): return True
                return False
            for i,j,*_ in pairs:
                a,b=lib["cores"][i][0],lib["chains"][j][0]
                s,k,inds=graph(a,b)
                if panel=="rypar":
                    native_fz,expanded_fz=ry.loc[(mid,k)].to_numpy()
                else:
                    native_fz=expanded_fz=float(np.sum(vec[mid][inds],dtype=np.float64))
                if not np.isfinite(native_fz+expanded_fz): raise ValueError("Missing network score")
                for name,bucket in arm_scores.items():
                    if name=="fp_only" or supports(j,name):
                        value=float(native_fz if name=="native" else expanded_fz)
                        bucket[k]=max(value,bucket.get(k,-np.inf))
            outputs[mid]=dict(views=list(g),donors=donors,arms=arm_scores)
        out=HERE/f"{panel}_chemical_scores.json"
        out.write_text(json.dumps(outputs,separators=(",",":")),encoding="utf8")
        manifest["panels"][panel]=dict(input=sha(data),native=sha(native),output=sha(out))
        print(panel,len(outputs),flush=True)
    (HERE/"chemical_freeze.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")


if __name__=="__main__":
    run()
