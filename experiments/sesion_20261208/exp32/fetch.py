"""Fetch only inference sources and the pinned weights from the authors' public FLARE release."""
from hashlib import sha256
import json
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import requests

HERE = Path(__file__).resolve().parent
COMMIT = "c1cd2736dc699b3c2751672b4be9db278b04c896"
PROJECT = "HassounLab/FLARE"


def main():
    session = requests.Session()
    metadata = session.get(f"https://huggingface.co/api/spaces/{PROJECT}/tree/{COMMIT}",
                           params={"recursive":"true","limit":300}, timeout=30)
    metadata.raise_for_status()
    folder = HERE / "upstream"
    folder.mkdir(exist_ok=True)
    manifest = {}
    for entry in metadata.json():
        path = entry["path"]
        if entry["type"] != "file" or not (path in {"README.md","LICENSE","params.yaml","pretrained_models/flare.ckpt"}
                    or (path.startswith(("flare/", "massspecgym/")) and path.endswith(".py"))):
            continue
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.stat().st_size != entry["size"]:
            response = session.get(f"https://huggingface.co/spaces/{PROJECT}/resolve/{COMMIT}/{path}", timeout=240)
            response.raise_for_status()
            assert len(response.content) == entry["size"]
            target.write_bytes(response.content)
        data = target.read_bytes()
        digest = sha256(data).hexdigest()
        if "lfs" in entry:
            assert digest == entry["lfs"]["oid"]
        else:
            from hashlib import sha1
            assert sha1(b"blob " + str(len(data)).encode() + b"\x00" + data).hexdigest() == entry["oid"]
        manifest[path] = digest
    assert "pretrained_models/flare.ckpt" in manifest
    package = session.get("https://pypi.org/pypi/dgllife/0.3.2/json", timeout=20)
    package.raise_for_status()
    wheel, = (x for x in package.json()["urls"] if x["filename"].endswith(".whl"))
    assert wheel["digests"]["sha256"] == "83147cf8972fd55f3bcbc9ab940c826fd8f85fd6c7973ae8daad2e472228e488"
    response = session.get(wheel["url"], timeout=45)
    response.raise_for_status()
    assert sha256(response.content).hexdigest() == wheel["digests"]["sha256"]
    with ZipFile(BytesIO(response.content)) as z:
        for name in ("dgllife/utils/featurizers.py","dgllife/model/gnn/gcn.py"):
            path = HERE / "dgl_source" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(name))
    (HERE / "upstream.json").write_text(json.dumps(dict(repo=PROJECT,commit=COMMIT,sha256=manifest), indent=2), encoding="utf-8")
    print(len(manifest), manifest["pretrained_models/flare.ckpt"], flush=True)


if __name__ == "__main__":
    main()
