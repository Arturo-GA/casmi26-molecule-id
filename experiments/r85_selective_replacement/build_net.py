"""Reproducible private training packet, with no evaluation answers or competition submission."""
import base64
import hashlib
import json
import sys
import zlib

from common import CACHE, HERE, PREV, read, save, sha

REF="jarturo/casmi26-r85-conditional-spectra"


def build():
    manifest=read(HERE/"references.json")
    features=(PREV/"features.py").read_bytes()+b"\n"+(HERE/"conditions.py").read_bytes().replace(b"from features import ADDUCTS",b"")
    trainer=(HERE/"net.py").read_bytes()
    pin=dict(plan=sha(CACHE/"net_plan.npz"),protocol=sha(HERE/"PROTOCOL.txt"),train=manifest["train"],
             features=hashlib.sha256(features).hexdigest(),trainer=hashlib.sha256(trainer).hexdigest())
    assert pin["plan"]==manifest["plan"] and pin["protocol"]==manifest["protocol"]
    body=dict(arm="r85",pins=pin)
    for name,content in [("features.py",features),("train.py",trainer),("plan.npz",(CACHE/"net_plan.npz").read_bytes())]:
        body[name]=base64.b64encode(content).decode()
    raw=json.dumps(body,sort_keys=True,separators=(",",":")).encode()
    blob=base64.b64encode(zlib.compress(raw,9)).decode()
    script=(PREV/"bootstrap.py").read_text(encoding="utf-8")+f"\nlaunch({blob!r},{hashlib.sha256(raw).hexdigest()!r})\n"
    for name,src in [("features",features),("train",trainer),("kernel",script)]: compile(src,name,"exec")
    dst=CACHE/"kernel"
    dst.mkdir(exist_ok=True)
    (dst/"kernel.py").write_text(script,encoding="utf-8",newline="\n")
    use_gpu="--cpu" not in sys.argv
    save(dst/"kernel-metadata.json",dict(id=REF,title="CASMI26 R85 Conditional Spectra",language="python",kernel_type="script",
         code_file="kernel.py",is_private=True,enable_gpu=use_gpu,enable_tpu=False,enable_internet=False,kernel_sources=[],
         competition_sources=["enveda-CASMI26-molecule-id-mass-spectra"],dataset_sources=["metric/rdkit-2026-3-3-wheel"]))
    save(HERE/"net_build.json",dict(**pin,ref=REF,kernel=sha(dst/"kernel.py"),gpu_requested=use_gpu))
    print(REF,(dst/"kernel.py").stat().st_size,flush=True)


if __name__=="__main__":
    build()
