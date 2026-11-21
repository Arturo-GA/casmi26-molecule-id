"""Retrieve immutable output from the private pre-library notebook. Read-only on Kaggle."""
import argparse
from datetime import datetime,timezone
import sys
import time

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiDownloadKernelOutputRequest,ApiGetKernelRequest,ApiListKernelSessionOutputRequest

from common import RESULTS,WORK,read,save,sha


def fetch(api,ref,version,name,folder):
    req=ApiDownloadKernelOutputRequest()
    req.owner_slug,req.kernel_slug=ref.split("/")
    req.version_number,req.file_path=version,name
    with api.build_kaggle_client() as client:
        reply=client.kernels.kernels_api_client.download_kernel_output(req)
    response=reply if isinstance(reply,requests.Response) else requests.get(reply.url,stream=True,timeout=120)
    path=folder/name
    part=path.with_name(path.name+".part")
    with response,part.open("wb") as stream:
        response.raise_for_status()
        for chunk in response.iter_content(1<<18):
            stream.write(chunk)
    part.replace(path)


def run(version,wait):
    plan=read(RESULTS/"core_build.json")
    ref=plan["ref"]
    api=KaggleApi()
    api.authenticate()
    now=lambda:datetime.now(timezone.utc).isoformat()
    if not (RESULTS/"launch.json").exists():
        req=ApiGetKernelRequest()
        req.user_name,req.kernel_slug=ref.split("/")
        with api.build_kaggle_client() as c:
            k=c.kernels.kernels_api_client.get_kernel(req)
        import hashlib
        assert k.metadata.current_version_number==version and hashlib.sha256(k.blob.source.encode()).hexdigest()==plan["code"]
        save(RESULTS/"launch.json",dict(utc=now(),ref=ref,version=version,code=plan["code"],accelerator_requested="NvidiaTeslaT4",
                                       timeout=32400,private=True,competition_submission=False))
    last=None
    while True:
        try:
            result=api.kernels_status(f"{ref}/{version}")
        except requests.RequestException:
            if not wait:
                raise
            time.sleep(55)
            continue
        phase=str(result.status).split(".")[-1]
        if phase!=last:
            save(RESULTS/"core_state.json",dict(phase=phase,ref=ref,version=version,utc=now()))
            print(phase,flush=True)
            last=phase
        if phase in {"COMPLETE","ERROR","CANCELLED","CANCELED"}:
            break
        if not wait:
            return
        time.sleep(55)
    folder=WORK/f"remote_v{version}"
    folder.mkdir(exist_ok=True)
    req=ApiListKernelSessionOutputRequest()
    req.user_name,req.kernel_slug=ref.split("/")
    req.page_size=500
    names=set()
    with api.build_kaggle_client() as c:
        while True:
            page=c.kernels.kernels_api_client.list_kernel_session_output(req)
            names.update(f.to_dict().get("fileName") or f.to_dict()["name"] for f in page.files)
            if not req.page_token:
                (folder/"log.json").write_text(page.log or "[]",encoding="utf-8")
            if not page.next_page_token:
                break
            req.page_token=page.next_page_token
    save(folder/"output_names.json",sorted(names))
    for name in ("r94_lock.json","r94_confidence.csv","r94_base.csv","v43_execution_receipt.json","r80_main_spectral.json",
                 "r68_engine2_mask.json","spectral_parallax_report.json","v8_report.json","merge_report.json",
                 "submission.csv","frozen_candidate_evidence.parquet"):
        if name in names:
            for attempt in range(4):
                try:
                    fetch(api,ref,version,name,folder)
                    break
                except (requests.RequestException,OSError):
                    if attempt==3:
                        raise
                    time.sleep(8)
    if "r94_lock.json" not in names:
        raise RuntimeError(f"Remote notebook {phase}. See {folder/'log.json'}")
    lock=read(folder/"r94_lock.json")
    panel=read(RESULTS/"panel.json")
    assert lock["base"]==sha(folder/"r94_base.csv")==sha(folder/"submission.csv")
    assert lock["confidence"]==sha(folder/"r94_confidence.csv") and lock["n"]==panel["reserve"]
    assert lock["protocol"]==panel["protocol"] and lock["queries"]==panel["observed"] and lock["mask"]==panel["mask"]
    assert lock["main_errors"]==0 and lock["placeholders"]==0
    save(RESULTS/"core_receipt.json",dict(**lock,version=version,ref=ref,utc=now(),phase=phase))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--version",type=int,default=1)
    p.add_argument("--wait",action="store_true")
    args=p.parse_args()
    run(args.version,args.wait)
