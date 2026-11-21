"""Build private Kaggle scripts. Only row offsets, conditional training labels and code travel."""
import ast
import base64
import hashlib
import json
import sys
import zlib

from curate import CACHE, HERE, save_json, sha

SLUGS = {"r81": "casmi26-r81-adduct-profiles", "r82": "casmi26-r82-energy-response"}


def build(arm, roster):
    plan = CACHE / (("r82" if arm == "r83" else arm) + ".npz")
    assert sha(plan) == roster["r82" if arm == "r83" else arm]["sha256"]
    assert roster["protocol"] == sha(HERE / "PROTOCOL.txt")
    pins = dict(plan=sha(plan), protocol=roster["protocol"], train=roster["train"],
                features=sha(HERE / "features.py"), trainer=sha(HERE / "train.py"))
    trainer = (HERE / "train.py").read_bytes()
    if arm == "r83":
        original = trainer.decode()
        selected = [ast.get_source_segment(original, node) for node in ast.parse(original).body
                    if isinstance(node, ast.FunctionDef) and node.name in {"heldout_isomers", "read_rows"}]
        control = (HERE / "control_train.py").read_text(encoding="utf-8")
        statement = "from train import heldout_isomers, read_rows"
        assert len(selected) == 2 and control.count(statement) == 1
        trainer = control.replace(statement, "\n\n".join(selected)).encode()
        receipt = json.loads((HERE / "r82_receipt.json").read_bytes())
        pins.update(protocol=sha(HERE / "R83.txt"), trainer=hashlib.sha256(trainer).hexdigest(),
                    fit=receipt["fit"], valid=receipt["validation"], internal_queries=receipt["internal_isomers"]["queries"])
    data = dict(arm=arm, pins=pins)
    for name, contents in [("plan.npz", plan.read_bytes()), ("features.py", (HERE / "features.py").read_bytes()), ("train.py", trainer)]:
        data[name] = base64.b64encode(contents).decode()
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    packed = base64.b64encode(zlib.compress(raw, 9)).decode()
    digest = hashlib.sha256(raw).hexdigest()
    script = (HERE / "bootstrap.py").read_text(encoding="utf-8") + f"\nlaunch({packed!r}, {digest!r})\n"
    compile(script, "kernel.py", "exec")
    folder = CACHE / arm
    folder.mkdir(exist_ok=True)
    (folder / "kernel.py").write_text(script, encoding="utf-8", newline="\n")
    title = {"r81": "CASMI26 R81 Adduct Profiles", "r82": "CASMI26 R82 Energy Response", "r83": "CASMI26 R83 Single Energy Controls"}[arm]
    slug = "casmi26-r83-single-energy-controls" if arm == "r83" else SLUGS[arm]
    meta = dict(id="jarturo/" + slug, title=title, language="python", kernel_type="script",
                code_file="kernel.py", is_private=True, enable_gpu=True, enable_tpu=False, enable_internet=False,
                competition_sources=["enveda-CASMI26-molecule-id-mass-spectra"], dataset_sources=["metric/rdkit-2026-3-3-wheel"],
                kernel_sources=[])
    save_json(folder / "kernel-metadata.json", meta)
    return dict(**pins, ref=meta["id"], kernel=sha(folder / "kernel.py"), bytes=(folder / "kernel.py").stat().st_size)


if __name__ == "__main__":
    roster = json.loads((HERE / "training.json").read_bytes())
    controls = sys.argv[1:] == ["r83"]
    results = {a: build(a, roster) for a in (["r83"] if controls else SLUGS)}
    save_json(HERE / ("r83_build.json" if controls else "build.json"), results)
    print(json.dumps(results), flush=True)
