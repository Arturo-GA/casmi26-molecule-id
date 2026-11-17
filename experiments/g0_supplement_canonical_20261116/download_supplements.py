"""Download four pinned public arrays only; no targets, SMILES decoding or training."""
import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import hashlib
import json
import math
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLD=ROOT/"data/external/pubchem_membership_20261116"
sys.path.insert(0,str(ROOT/"experiments/pubchem_membership_20261116"))
import check_membership as limits
CPU0,WALL0=time.process_time(),time.monotonic()
DATASET="dmitriigluzdov/casmi26-pubchem-popularity-prior"
VERSION=13;CAP=10_000_000;CONTROL_RESERVE=262_144
MANIFESTS={
 "delta":("MANIFEST_DELTA.json","952f5499372d2c50f463e2dd04f5622c5611ec61006cd23079a62cb016740376",36303),
 "growth":("GROWTH_MANIFEST.json","cae173a5ab7e21c4d86a57579ce1bd106f96502a11fbbac8cdf1205a07e5e73c",11177)}
SIZES={"delta_pc_off.npy":290560,"delta_pc_smiles.npy":2320603,
       "growth_pc_off.npy":89552,"growth_pc_smiles.npy":559296}
LEDGER={"dataset":DATASET,"version":VERSION,"budget_bytes":CAP,
        "control_metadata_budget_reserve_bytes":CONTROL_RESERVE,"charged_body_bytes":0,
        "received_body_bytes":0,"requests":[],"independent_of_B5":True}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()

def load(path):return json.loads(Path(path).read_text(encoding="utf-8"))

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    os.replace(temp,path)

def guard():
    assert time.process_time()-CPU0<590,"B6 CPU cap"
    assert LEDGER["charged_body_bytes"]+CONTROL_RESERVE<=CAP,"B6 byte cap"
    return limits.memory()

def schema(path,name,n):
    import numpy as np
    with Path(path).open("rb") as stream:
        version=np.lib.format.read_magic(stream)
        assert version in ((1,0),(2,0)),"Unexpected NPY version"
        shape,fortran,dtype=(np.lib.format.read_array_header_1_0(stream) if version==(1,0)
                             else np.lib.format.read_array_header_2_0(stream))
        offset=stream.tell()
    assert len(shape)==1 and not fortran and not dtype.hasobject
    assert offset+math.prod(shape)*dtype.itemsize==path.stat().st_size
    if "_off" in name:
        assert shape==(n+1,) and dtype.str in ("<i8","<u8"),"Offset schema differs"
        if name.startswith("growth"):assert dtype.str=="<i8"
    else:
        assert dtype==np.dtype("u1"),"SMILES blob is not byte array"
        if name.startswith("growth"):assert shape==(559168,)
    return {"npy_version":list(version),"dtype":dtype.str,"shape":list(shape),
            "fortran_order":bool(fortran),"data_offset":offset,"payload_values_read":False}

def download(client,session,spec):
    from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
    name=spec["file_name"];size=spec["bytes"]
    target=HERE/"data"/name;partial=target.with_name(target.name+".part")
    assert name in SIZES and not target.exists() and not partial.exists()
    request=ApiDownloadDatasetRequest();request.owner_slug="dmitriigluzdov"
    request.dataset_slug="casmi26-pubchem-popularity-prior"
    request.dataset_version_number=VERSION;request.file_name=name
    url=client.datasets.dataset_api_client.download_dataset(request).request.url
    LEDGER["charged_body_bytes"]+=size+1;guard()
    rec={"file_name":name,"expected_bytes":size,"reserved_bytes":size+1,
         "received_bytes":0,"status":"reserved"}
    LEDGER["requests"].append(rec);save(HERE/"DOWNLOAD_LEDGER.json",LEDGER)
    digest=hashlib.sha256()
    try:
        with session.get(url,stream=True,allow_redirects=False,headers={"Accept-Encoding":"identity"},timeout=(15,45)) as response:
            rec["http_status"]=response.status_code
            assert response.status_code==200,"Unexpected response status"
            assert response.headers.get("Content-Encoding","identity")=="identity"
            assert int(response.headers.get("Content-Length","-1"))==size,"Unexpected response length"
            rec["content_length"]=size;rec["etag"]=response.headers.get("ETag")
            with partial.open("xb") as out:
                left=size
                while left:
                    block=response.raw.read(min(64<<10,left),decode_content=False)
                    if not block:raise RuntimeError("Short body")
                    left-=len(block);rec["received_bytes"]+=len(block)
                    LEDGER["received_body_bytes"]+=len(block)
                    out.write(block);digest.update(block);guard()
                sentinel=response.raw.read(1,decode_content=False)
                if sentinel:
                    rec["received_bytes"]+=1;LEDGER["received_body_bytes"]+=1
                    raise RuntimeError("Oversized body")
        assert partial.stat().st_size==size and digest.hexdigest()==spec["sha256"],"Published SHA mismatch"
        npy=schema(partial,name,spec["rows"])
        os.replace(partial,target)
        rec.update(status="complete",sha256=digest.hexdigest(),npy=npy)
        save(HERE/"DOWNLOAD_LEDGER.json",LEDGER)
        result={**spec,"path":str(target.relative_to(HERE)),"sha256":digest.hexdigest(),
                "published_hash_verified":True,"npy":npy,"dataset":DATASET,"version":VERSION}
        save(HERE/"data/receipts"/(name+".json"),result)
        return result
    except Exception as error:
        rec.update(status="STOPPED",error_type=type(error).__name__)
        save(HERE/"DOWNLOAD_LEDGER.json",LEDGER)
        raise RuntimeError("Download stopped; inspect sanitized ledger") from None

def main():
    limits.MEMORY_LIMIT=512*1024**2
    resources=limits.resource_limits()
    assert (HERE/"PROTOCOL.txt").is_file(),"Curator protocol must be fixed first"
    assert not (HERE/"DOWNLOAD_LEDGER.json").exists(),"Preserve prior attempt; technical review required"
    assert not (HERE/"DOWNLOAD_FREEZE.json").exists()
    (HERE/"data/receipts").mkdir(parents=True,exist_ok=True)
    specs=[];manifest_pins={}
    for prefix,(name,expected,n) in MANIFESTS.items():
        path=OLD/name;assert sha(path)==expected
        old_receipt=load(OLD/(name+".download.json"))
        assert old_receipt["dataset"]==DATASET and old_receipt["version"]==VERSION
        assert old_receipt["file_sha256"]==expected
        manifest=load(path);manifest_pins[name]=expected
        for suffix in ("off","smiles"):
            filename=f"{prefix}_pc_{suffix}.npy";record=manifest["files"][filename]
            assert record["bytes"]==SIZES[filename]
            specs.append({"file_name":filename,"bytes":record["bytes"],"sha256":record["sha256"],
                          "rows":n,"manifest":name,"manifest_sha256":expected})
    assert sum(r["bytes"] for r in specs)==3260011 and len(specs)==4
    fixed={name:sha(HERE/name) for name in ("download_supplements.py","DOWNLOAD_PROTOCOL.txt","PROTOCOL.txt")}
    freeze={"phase":"before_download","dataset":DATASET,"version":VERSION,"files":specs,
            "source_manifest_sha256":manifest_pins,"code_protocol_sha256":fixed,
            "limits_helper_sha256":sha(Path(limits.__file__)),"cpu_limit_seconds_B6":600,
            "memory_limit_bytes":512*1024**2,"transfer_cap_bytes_B6":CAP,"independent_of_B5":True}
    save(HERE/"DOWNLOAD_FREEZE.json",freeze);save(HERE/"DOWNLOAD_LEDGER.json",LEDGER)
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi
    api=KaggleApi();api.authenticate()
    with api.build_kaggle_client() as client,requests.Session() as session:
        results=[download(client,session,spec) for spec in specs]
    for name,expected in fixed.items():assert sha(HERE/name)==expected,"Frozen source changed"
    result={"status":"COMPLETE_FOUR_PINNED_ARRAYS_NO_IDENTITY_EVALUATION","dataset":DATASET,"version":VERSION,
            "files":results,"source_rows_total":47480,"received_body_bytes":LEDGER["received_body_bytes"],
            "charged_body_bytes":LEDGER["charged_body_bytes"],"control_metadata_budget_reserve_bytes":CONTROL_RESERVE,
            "transfer_cap_bytes_B6":CAP,"freeze_sha256":sha(HERE/"DOWNLOAD_FREEZE.json"),
            "ledger_sha256":sha(HERE/"DOWNLOAD_LEDGER.json"),"resources":{"cpu_seconds":time.process_time()-CPU0,
            "wall_seconds":time.monotonic()-WALL0,**guard(),**resources},
            "target_rows_read":0,"fingerprints_read":False,"smiles_decoded":False,
            "B5_ledger_modified":False,"gpu_hours":0,"cloud_usd":0,"G0_passed":False}
    assert result["received_body_bytes"]==3260011 and result["charged_body_bytes"]==3260015
    save(HERE/"DOWNLOADS.json",result)
    print(json.dumps({k:result[k] for k in ("status","received_body_bytes","charged_body_bytes","source_rows_total","resources")}))

if __name__=="__main__":
    try:main()
    except Exception as error:
        print(json.dumps({"status":"STOPPED","error_type":type(error).__name__,"detail":"See sanitized ledger; no URL printed."}))
        raise SystemExit(1)
