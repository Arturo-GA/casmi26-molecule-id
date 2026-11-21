"""Prepare a private research kernel without uploading it. No submission entry point."""
import ast
import base64
import hashlib
import json
import zlib
from pathlib import Path

import pyarrow.parquet as pq

from prepare import CACHE, EXP, HERE, ROOT, save_json, sha


def external_source():
    # The corrected R78 CPU adapter implements the optional mass-file schema.
    path = EXP/"r78_v589_fresh_confirmation/resume_extlib_cpu.py"
    body = path.read_text(encoding="utf-8")
    funcs = {fn.name: ast.get_source_segment(body, fn) for fn in ast.parse(body).body
             if isinstance(fn, ast.FunctionDef)}
    return "\n\n".join([funcs["lookup_input"], funcs["ext_slice"]])


def main():
    panel = json.loads((HERE/"panel.json").read_bytes())
    assert sha(HERE/"PROTOCOL.txt") == panel["protocol"]
    for file, field in [("mask.json", "mask"), ("queries.parquet", "queries"), ("query_rows.json", "query_rows")]:
        assert sha(CACHE/file) == panel[field], file
    src = ROOT/"research/r74_v589_audit/upstream"
    nb = next(src.glob("*.ipynb"))
    pinned = json.loads((src.parent/"BASE.json").read_bytes())
    assert sha(nb) == pinned["notebook_sha256"]
    cells = json.loads(nb.read_bytes())["cells"]
    outer = {str(i): "".join(cells[i]["source"]) for i in (5,6,13,14,15,16,17,18,20,21,23,24)}
    legacy = EXP/"r69_fresh_mass_confirmation/consumers/upload"
    legacy_files = ["legacy_mask.py", "component_mask.py", "engine2_mask.py", "pubchem_mask.py",
                    "metric_key.py", "engine1_weight_pins.json", "bootstrap.py", "reference_identity_lookup.parquet",
                    "public_0480.ipynb"]
    pins = {n: sha(legacy/n) for n in legacy_files}
    legacy_receipt = json.loads((legacy/"launch_manifest.json").read_bytes())
    assert all(legacy_receipt["files"][n] == value for n, value in pins.items())
    query_data = pq.read_table(CACHE/"queries.parquet").to_pylist()
    observed = hashlib.sha256(json.dumps(query_data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    source_models = json.loads((EXP/"r74_v589_amine_transfer/run/control_lock.json").read_bytes())
    packet = dict(v589=sha(nb), outer=outer, cell12=hashlib.sha256("".join(cells[12]["source"]).encode()).hexdigest(),
                  observed=observed, mask_sha=panel["mask"], mask=base64.b64encode((CACHE/"mask.json").read_bytes()).decode(),
                  pins=pins, train=panel["train"], spectra=panel["spectra"], protocol=panel["protocol"],
                  indices=json.loads((CACHE/"query_rows.json").read_bytes()), prior=legacy_receipt["prior_full_sha256"],
                  scorers={"casmi26-scorer-train-v80":source_models["v80"], "casmi-spectrum-model-v1":source_models["public"]},
                  code={"component_mask.py": (HERE/"masking.py").read_text(encoding="utf-8"),
                        "r80_adapter.py": (HERE/"adapter.py").read_text(encoding="utf-8"),
                        "r80_external.py": external_source()})
    packed = json.dumps(packet, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(packed).hexdigest()
    compressed = base64.b64encode(zlib.compress(packed, 9)).decode()
    driver = f"PACK = {compressed!r}\nDIGEST = {digest!r}\n" + (HERE/"kernel.py").read_text(encoding="utf-8")
    compile(driver, "r80_kernel", "exec")
    folder = CACHE/"kernel"
    folder.mkdir(exist_ok=True)
    (folder/"kernel.py").write_text(driver, encoding="utf-8", newline="\n")
    meta = json.loads((src/"kernel-metadata.json").read_bytes())
    meta = {k: meta[k] for k in ("dataset_sources", "kernel_sources", "competition_sources")}
    meta["dataset_sources"] += ["jarturo/casmi26-r69-paired-consumer-inputs"]
    meta.update(id="jarturo/casmi26-r80-v589-polarity-baseline", title="CASMI26 R80 V589 Polarity Baseline",
                language="python", kernel_type="script", code_file="kernel.py", is_private=True,
                enable_gpu=True, enable_tpu=False, enable_internet=False)
    save_json(folder/"kernel-metadata.json", meta)
    manifest = dict(kernel_sha=sha(folder/"kernel.py"), packet_sha=digest, file_bytes=(folder/"kernel.py").stat().st_size,
                    protocol=panel["protocol"], observed=observed, mask_sha=panel["mask"], identities=panel["identities"],
                    spectra=panel["spectra"], source_sha=sha(nb), scorer_sha=packet["scorers"], private=True)
    save_json(HERE/"build.json", manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
