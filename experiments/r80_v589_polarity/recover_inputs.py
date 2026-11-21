"""Read-only acquisition of the published artifacts and versioned references for R80 v1."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import zipfile

import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest, ApiGetDatasetRequest
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiListKernelSessionOutputRequest

from finish import REF, fetch
from recover_v1 import HERE, MOUNTS, ORIGINAL, REC, packet, sha, write

ARTIFACTS = ("submission.csv","submission_before_mass_lead.csv","merge_report.json","v8_report.json",
             "spectral_parallax_report.json","spectral_parallax_audit.csv","v43_execution_receipt.json",
             "v43_mounted_input_hashes.json","r80_main_spectral.json","r68_engine2_mask.json",
             "neural_public.parquet","neural_ours.parquet","neural_candidate_features.parquet",
             "frozen_candidate_evidence.parquet","r80_queries/test.parquet","r80_code/mask.json","ours_bundle/final_model.pt")
REFS = {"takumuhata/casmi26-extlib":(2,("ext_meta.parquet","ext_mass.parquet","ext_mz.npy","ext_in.npy")),
        "samartalwar/casmi-2026-spectral-library-massbankharmonized":(1,("spectra.parquet",))}


def reference(api,slug,version,name,size,previous_digest):
    req=ApiDownloadDatasetRequest()
    req.owner_slug,req.dataset_slug=slug.split("/")
    req.dataset_version_number,req.file_name,req.raw=version,name,True
    path=MOUNTS/req.dataset_slug/name
    if path.exists() and path.stat().st_size==size and previous_digest and sha(path)==previous_digest:
        return previous_digest
    path.parent.mkdir(parents=True,exist_ok=True)
    with api.build_kaggle_client() as c:
        data=c.datasets.dataset_api_client.download_dataset(req)
    response=data if isinstance(data,requests.Response) else requests.get(data.url,stream=True,timeout=180)
    part=path.with_name(name+".part")
    with response,part.open("wb") as dest:
        response.raise_for_status()
        for chunk in response.iter_content(1 << 19):
            dest.write(chunk)
    if zipfile.is_zipfile(part):
        raw=path.with_name(name+".raw")
        with zipfile.ZipFile(part) as archive, archive.open(name) as src, raw.open("wb") as dest:
            shutil.copyfileobj(src,dest)
        part.unlink()
        part=raw
    assert part.stat().st_size==size
    digest=sha(part)
    if previous_digest:
        assert digest==previous_digest, name
    os.replace(part,path)
    return digest


def collect():
    import hashlib
    _,build=packet()
    REC.mkdir(parents=True,exist_ok=True)
    api=KaggleApi()
    api.authenticate()
    req=ApiGetKernelRequest()
    req.user_name,req.kernel_slug=REF.split("/")
    ls=ApiListKernelSessionOutputRequest()
    ls.user_name,ls.kernel_slug=req.user_name,req.kernel_slug
    ls.page_size=500
    names=[]
    with api.build_kaggle_client() as c:
        service=c.kernels.kernels_api_client
        info=service.get_kernel(req)
        assert info.metadata.current_version_number==1 and hashlib.sha256(info.blob.source.encode()).hexdigest()==build["kernel_sha"]
        while True:
            out=service.list_kernel_session_output(ls)
            names.extend(f.to_dict().get("fileName") or f.to_dict()["name"] for f in out.files)
            if not ls.page_token:
                (REC/"session_log.json").write_text(out.log,encoding="utf-8")
            if not out.next_page_token:
                break
            ls.page_token=out.next_page_token
    assert len(names)==len(set(names)) and set(ARTIFACTS)<=set(names)
    write(REC/"outputs.json",[dict(path=n) for n in names])
    def artifact(name):
        path=ORIGINAL/name
        path.parent.mkdir(parents=True,exist_ok=True)
        fetch(api,1,name,path)
    with ThreadPoolExecutor(5) as executor:
        list(executor.map(artifact,ARTIFACTS))
    manifest=REC/"reference_versions.json"
    old=json.loads(manifest.read_bytes()) if manifest.exists() else {}
    receipt=HERE/"recovery_v1.json"
    if receipt.exists():
        old=json.loads(receipt.read_bytes())["sources"]
    refs={}
    for slug,(version,files) in REFS.items():
        q=ApiGetDatasetRequest()
        q.owner_slug,q.dataset_slug=slug.split("/")
        with api.build_kaggle_client() as c:
            ds=c.datasets.dataset_api_client.get_dataset(q).to_dict()
        prior=old.get(slug,{})
        if ds["currentVersionNumber"]==version:
            sizes={f.name:f.total_bytes for f in api.dataset_list_files(slug).files if f.name in files}
            updated=ds["lastUpdated"]
        else:
            assert prior.get("version")==version
            sizes,updated=prior["bytes"],prior["last_updated"]
        assert updated<"2026-11-11" and set(sizes)==set(files)
        with ThreadPoolExecutor(4) as executor:
            pending={n:executor.submit(reference,api,slug,version,n,sizes[n],prior.get("sha256",{}).get(n)) for n in files}
            hashes={n:v.result() for n,v in pending.items()}
        refs[slug]=dict(version=version,id=ds["id"],last_updated=updated,sha256=hashes,bytes=sizes)
    write(manifest,refs)


if __name__=="__main__":
    collect()
