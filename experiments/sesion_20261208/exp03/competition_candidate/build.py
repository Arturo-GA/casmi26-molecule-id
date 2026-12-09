"""Package the frozen public base and the original conjugate-tail rule."""

import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parents[1] / "baseline" / "kaggle_v1"
PUBLIC_KERNEL_VERSION = 379153727
ADAPTER = """\
from pathlib import Path as _ct_path
import subprocess as _ct_subprocess
import sys as _ct_sys
import tempfile as _ct_tempfile

if IS_RERUN:
    if not RUN_PIPELINE or not PIPELINE_DONE:
        raise RuntimeError("The public base must finish before the conjugate tail")
    with _ct_tempfile.TemporaryDirectory(prefix="conjugate-tail-", dir=ROOT) as _ct_folder:
        _ct_folder = _ct_path(_ct_folder)
        for _ct_name, _ct_source in _CT_SOURCES.items():
            (_ct_folder / _ct_name).write_text(_ct_source, encoding="utf-8")
        _ct_subprocess.run(
            [_ct_sys.executable, "-B", str(_ct_folder / "apply_conjugates.py"),
             "--competition", str(COMP), "--submission", str(ROOT / "submission.csv")],
            check=True,
        )
else:
    print("Conjugate tail: rerun only")
"""


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def build(output, metric, kernel):
    source_metadata = json.loads((UPSTREAM / "kernel-metadata.json").read_text(encoding="utf-8"))
    source_path = UPSTREAM / source_metadata["code_file"]
    original = source_path.read_bytes()
    notebook = json.loads(original)
    if len(notebook["cells"]) != 41:
        raise ValueError("Unexpected upstream notebook")
    modules = {
        "apply_conjugates.py": HERE / "apply_conjugates.py",
        "chemistry.py": HERE.parent / "chemistry.py",
        "spectra.py": HERE.parent / "spectra.py",
        "retrieve.py": HERE.parent / "retrieve.py",
        "metric_key.py": metric,
    }
    embedded = {name: path.read_text(encoding="utf-8") for name, path in modules.items()}
    for name, source in embedded.items():
        compile(source, name, "exec")
    integration = "_CT_SOURCES = " + repr(embedded) + "\n\n" + ADAPTER
    compile(integration, "conjugate-tail", "exec")
    notebook["cells"].append(dict(cell_type="code", id="casmi26-conjugate-tail",
                                  execution_count=None, metadata={}, outputs=[],
                                  source=integration))
    output.mkdir(exist_ok=True, parents=True)
    metadata = dict(source_metadata, id=kernel, title="CASMI26 0.531 with conjugate tail",
                    code_file="casmi26-conjugate-tail.ipynb", is_private=True)
    metadata.pop("id_no", None)
    rendered = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode()
    (output / metadata["code_file"]).write_bytes(rendered)
    metadata_bytes = (json.dumps(metadata, indent=2) + "\n").encode()
    (output / "kernel-metadata.json").write_bytes(metadata_bytes)
    report = {
        "upstream": source_metadata["id"],
        "upstream_notebook_version": 1,
        "upstream_script_version_id": PUBLIC_KERNEL_VERSION,
        "upstream_sha256": digest(original),
        "notebook_sha256": digest(rendered),
        "metadata_sha256": digest(metadata_bytes),
        "preserved_cells": len(notebook["cells"]) - 1,
        "embedded_sources_sha256": {name: digest(source.encode()) for name, source in embedded.items()},
        "added_dataset_sources": [],
        "ranking_policy": "original conjugate inventory, up to three trailing positions, atomic official-key ties",
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "kernel")
    parser.add_argument("--metric", required=True, type=Path)
    parser.add_argument("--kernel", required=True, metavar="OWNER/SLUG")
    args = parser.parse_args()
    report = build(args.output, args.metric, args.kernel)
    (HERE / "freeze.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
