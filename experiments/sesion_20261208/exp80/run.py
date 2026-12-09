"""Bounded, resumable CPU evaluation of frozen atlas policies on remaining molecules."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import disk_usage
import sys
from time import monotonic, sleep

import pandas as pd
import requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT/"exp64/numba_cache"))
sys.path.insert(0,str(ROOT/"exp70"))
from cohort import first, select
from download import cached
from rank_panel import model_bank,common,guards,unique_top


def write(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def cohort():
    sources=[ROOT/e/"cohort.json" for e in ("exp61","exp62","exp70")]
    old=[first.read(s) for s in sources]
    old.append(first.read(ROOT/"exp75/cohort_freeze.json")["cohort"])
    omit={mid for group in old for panel in group.values() for mid in panel}
    path=HERE/"cohort_freeze.json"
    if path.exists():
        result=first.read(path)
        assert result["protocol"]==first.sha(HERE/"PROTOCOL.md") and result["code"]==first.sha(Path(__file__))
        return result
    out={}
    counts={}
    for panel in ("rypar","ciead","myco"):
        src=ROOT/first.PANELS[panel]/"blind/casmi_blind_panel.parquet"
        assert first.sha(src)==first.read(src.parent/"blind_manifest.json")["sha256"]
        frame=pd.read_parquet(src)
        smi,base,_=first.lists(panel)
        out[panel]={}
        remaining=0
        for mid,view in frame.groupby("molecule_id",sort=True):
            if mid in omit:
                continue
            remaining+=1
            assert [first.key(s) for s in smi[mid][:3]]==base[mid][:3]
            out[panel][mid]=select(mid,view,frame,smi[mid])
        counts[panel]=dict(remaining=remaining,formula_adduct_eligible=sum(r is not None for r in out[panel].values()),
                           spectra_sha=first.sha(src))
    result=dict(protocol=first.sha(HERE/"PROTOCOL.md"),code=first.sha(Path(__file__)),by_source=counts,cohort=out,
                base=first.sha(ROOT/"exp64/blind.json"),excluded=[first.sha(s) for s in sources+[ROOT/"exp75/cohort_freeze.json"]])
    write(path,result)
    return result


class Quota(Exception):
    pass


def retrieve(model,pair,local,budget,until):
    stem="_".join(pair)
    prior=first.read(ROOT/"exp70"/(model+"_downloads.json")).get(stem) or cached(model,pair)
    if prior and prior["state"]=="complete":
        return ROOT/prior["file"],prior["sha256"]
    meta=local/(model+"_"+stem+".json")
    output=meta.with_suffix(".mgf")
    if meta.exists():
        r=first.read(meta)
        if r["state"]=="absent":
            return None,None
        if r["state"]=="complete" and output.stat().st_size==r["bytes"]:
            return output,r["sha256"]
    url="https://iceberg-ms.mit.edu/download_mgf"
    formula,sign=pair
    params=dict(formula=formula,adduct=first.ADDUCT[sign])
    if model=="glacier":
        params["model"]="glacier"
    marker=("DESCRIPTION="+model.upper()+" prediction").encode()
    tmp=output.with_suffix(".part")
    for attempt in range(3):
        try:
            if monotonic()>=until:
                raise Quota("time")
            if disk_usage(HERE).free<10*1024**3:
                raise Quota("disk space")
            with requests.get(url,params=params,stream=True,timeout=(10,70),headers={"Accept-Encoding":"identity"}) as res:
                if res.status_code==429:
                    h=res.headers.get("Retry-After","")
                    delay=60*(attempt+1)
                    if h.isdigit():
                        delay=max(1,int(h))
                    elif h:
                        try:
                            delay=max(1,(parsedate_to_datetime(h)-datetime.now(timezone.utc)).total_seconds())
                        except (ValueError,TypeError):
                            pass
                    if monotonic()+delay>=until:
                        raise Quota("time during server backoff")
                    sleep(delay)
                    continue
                if res.status_code==404:
                    write(meta,dict(state="absent",status=404))
                    return None,None
                res.raise_for_status()
                declared=int(res.headers.get("Content-Length") or 0)
                if declared>budget[0]:
                    raise Quota("download bytes")
                chunks=res.iter_content(128*1024)
                header=next(chunks,b"")
                budget[0]-=len(header)
                if b"MGF file not found" in header or (b"BEGIN IONS" not in header and res.url.rstrip("/")=="https://iceberg-ms.mit.edu"):
                    write(meta,dict(state="absent",status=res.status_code))
                    return None,None
                if marker not in header.split(b"END IONS",1)[0].splitlines():
                    raise ValueError("model marker mismatch")
                digest=sha256(header)
                with tmp.open("wb") as f:
                    f.write(header)
                    for chunk in chunks:
                        budget[0]-=len(chunk)
                        if budget[0]<0 or monotonic()>=until:
                            raise Quota("download or time budget")
                        f.write(chunk)
                        digest.update(chunk)
                n=tmp.stat().st_size
                if declared and n!=declared:
                    raise OSError("incomplete response")
                tmp.replace(output)
                write(meta,dict(state="complete",bytes=n,sha256=digest.hexdigest(),source=res.url))
                return output,digest.hexdigest()
        except (requests.RequestException,OSError,ValueError) as e:
            if attempt==2:
                raise
            sleep(2**attempt)
        finally:
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError("provider rate limit persisted")


def window(model,pair,records,frames,local,budget,until,seal):
    folder=HERE/("ranks_"+model)
    folder.mkdir(exist_ok=True)
    out=folder/("_".join(pair)+".json")
    if out.exists() and (r:=first.read(out))["cohort"]==seal:
        return r
    file,digest=retrieve(model,pair,local,budget,until)
    bank=None
    if file:
        assert first.sha(file)==digest
        bank,_=model_bank(file,*pair,model)
    result={}
    for panel,mid,r in records:
        cutoff=r["neutral_mass"]+first.PROTON*(1 if pair[1]=="pos" else -1)-1.5
        frame=frames[panel]
        result[mid]={}
        for name,who in (("real",mid),("donor",r["donor"])):
            view=frame[frame.molecule_id.eq(who)&frame.adduct.eq(first.ADDUCT[pair[1]])]
            assert len(view)
            result[mid][name]=common.query_ranks(bank,view,cutoff)[1] if bank else {}
    record=dict(cohort=seal,model=model,available=file is not None,raw_sha=digest,rows=result)
    write(out,record)
    return record


def run(args):
    c=cohort()
    seal=first.sha(HERE/"cohort_freeze.json")
    if args.prepare:
        print(c["by_source"],flush=True)
        return
    cache=HERE/"raw"
    cache.mkdir(exist_ok=True)
    budget=[int(args.gib*1024**3)-sum(f.stat().st_size for f in cache.glob("*.mgf"))]
    until=monotonic()+args.minutes*60
    frames={}
    groups=defaultdict(list)
    for panel,rows in c["cohort"].items():
        q=ROOT/first.PANELS[panel]/"blind/casmi_blind_panel.parquet"
        assert first.sha(q)==c["by_source"][panel]["spectra_sha"]
        frames[panel]=pd.read_parquet(q)
        for mid,r in rows.items():
            if r: groups[r["formula"],r["sign"]].append((panel,mid,r))
    order=sorted(groups,key=lambda p:sha256(("80:"+str(p)).encode()).hexdigest())
    errors={}
    for idx,pair in enumerate(order):
        if monotonic()>=until or budget[0]<=0:
            break
        for model in ("iceberg","glacier"):
            try:
                window(model,pair,groups[pair],frames,cache,budget,until,seal)
            except Quota as e:
                errors[model+"_"+"_".join(pair)]=str(e)
                until=0
                break
            except (requests.RequestException,OSError,ValueError,RuntimeError) as e:
                errors[model+"_"+"_".join(pair)]=str(e)[:250]
        write(HERE/"progress.json",dict(windows_visited=idx+1,windows=len(order),remaining_download_gib=budget[0]/1024**3,errors=errors))
        print(idx+1,"/",len(order),pair,flush=True)
    from report import finish
    finish(c,seal,errors)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--minutes",type=int,default=330)
    parser.add_argument("--gib",type=float,default=40)
    run(parser.parse_args())
