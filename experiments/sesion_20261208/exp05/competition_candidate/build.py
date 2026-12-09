"""Package a private local notebook from public sanpier .531 plus the PF1600 overlay."""

import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parents[1] / "baseline" / "kaggle_v1"
ADAPTER = """\
from pathlib import Path as _pf_path
import subprocess as _pf_subprocess
import sys as _pf_sys
import tempfile as _pf_temp

if IS_RERUN:
    if not RUN_PIPELINE or not PIPELINE_DONE:
        raise RuntimeError("The public base must finish before PF1600")
    _pf_inputs = [path.parent for path in _pf_path("/kaggle/input").rglob("public_index_manifest.json")
                  if (path.parent / "pf1600_spectra.parquet").is_file()
                  and (path.parent / "lotus_structures.parquet").is_file()]
    if len(_pf_inputs) != 1:
        raise RuntimeError("Attach precisely one public PF1600/LOTUS index")
    with _pf_temp.TemporaryDirectory(prefix="pf1600-code-", dir=ROOT) as _pf_folder:
        _pf_folder = _pf_path(_pf_folder)
        for _pf_name, _pf_source in _PF_SOURCES.items():
            (_pf_folder / _pf_name).write_text(_pf_source, encoding="utf-8")
        _pf_subprocess.run(
            [_pf_sys.executable, "-B", str(_pf_folder / "offline_apply.py"),
             "--dataset", str(_pf_inputs[0]), "--competition", str(COMP),
             "--baseline", str(ROOT / "submission.csv"), "--protocol-sha256", _PF_PROTOCOL],
            check=True,
        )
else:
    print("PF1600 overlay: rerun only")
"""


def sha(value):
    return hashlib.sha256(value).hexdigest()


def build(output, metric, kernel, dataset):
    original_metadata = json.loads((UPSTREAM / "kernel-metadata.json").read_text(encoding="utf-8"))
    upstream = (UPSTREAM / original_metadata["code_file"]).read_bytes()
    notebook = json.loads(upstream)
    if len(notebook["cells"]) != 41:
        raise ValueError("Unexpected sanpier .531 version")
    paths = (HERE / "offline_apply.py", HERE / "pf_index.py", HERE.parent / "pilot.py",
             HERE.parent / "occurrences.py", HERE.parent / "rank.py", metric)
    sources = {path.name: path.read_text(encoding="utf-8") for path in paths}
    for name, source in sources.items():
        compile(source, name, "exec")
    protocol = sha((HERE.parent / "PROTOCOL.md").read_bytes())
    new_source = f"_PF_PROTOCOL = {protocol!r}\n_PF_SOURCES = {sources!r}\n\n" + ADAPTER
    compile(new_source, "pf1600-cache", "exec")
    notebook["cells"].append(dict(cell_type="code", id="pf1600-lotus-tail", execution_count=None,
                                  metadata={}, outputs=[], source=new_source))
    output.mkdir(exist_ok=True, parents=True)
    metadata = dict(original_metadata, id=kernel, title="CASMI26 0.531 with PF1600 LOTUS tail",
                    code_file="casmi26-pf1600-lotus-tail.ipynb", is_private=True, enable_internet=False,
                    dataset_sources=original_metadata["dataset_sources"] + [dataset])
    metadata.pop("id_no", None)
    blob = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode()
    (output / metadata["code_file"]).write_bytes(blob)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    report = dict(upstream=original_metadata["id"], upstream_script_version_id=379153727,
                  upstream_sha256=sha(upstream), notebook_sha256=sha(blob), preserved_cells=41,
                  protocol_sha256=protocol, runtime_source_sha256={name: sha(source.encode())
                                                                  for name, source in sources.items()},
                  index_manifest_sha256=sha((HERE / "data" / "public_index_manifest.json").read_bytes()),
                  additional_dataset=dataset)
    (HERE / "freeze.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metric", required=True, type=Path)
    p.add_argument("--kernel", required=True, metavar="OWNER/SLUG")
    p.add_argument("--dataset", required=True, metavar="OWNER/SLUG")
    p.add_argument("--out", type=Path, default=HERE / "kernel")
    args = p.parse_args()
    build(args.out, args.metric, args.kernel, args.dataset)
