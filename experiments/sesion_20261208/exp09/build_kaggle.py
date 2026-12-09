"""Build the offline Kaggle adapter from the frozen direct simulator and .531 base."""

from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "baseline" / "kaggle_v1"
BASE_SHA = "69a1ae445005887b6e0d622436d09770d1ebd2b2ac977ed78e78747f0737c239"
INDEX = "jarturo/casmi26-isdb-lotus-v5-index"
ICE = "ahmedberatozer/casmi26-iceberg"
NAME = "casmi26-0531-direct-ice-top5"

ADAPTER = """
from pathlib import Path as _direct_path
from tempfile import TemporaryDirectory as _direct_temp
from zipfile import ZipFile as _direct_zipfile
import hashlib as _direct_hash
import subprocess as _direct_sub
import sys as _direct_sys

def _direct_one(name):
    paths = list(_direct_path('/kaggle/input').rglob(name))
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one input named {name}, found {len(paths)}')
    return paths[0]

if IS_RERUN:
    if not RUN_PIPELINE or not PIPELINE_DONE:
        raise RuntimeError('Public CASMI base did not finish')
    _direct_index = _direct_one('casmi_isdb_lotus_v5.npz')
    _direct_ice = _direct_one('ice_runner.py').parent
    with _direct_index.open('rb') as _direct_handle:
        if _direct_hash.file_digest(_direct_handle, 'sha256').hexdigest() != _direct_expected_index:
            raise ValueError('Unexpected ISDB archive')
    with _direct_temp(dir=ROOT) as _direct_tmp:
        _direct_dir = _direct_path(_direct_tmp)
        for _direct_name, _direct_source in _direct_modules.items():
            (_direct_dir / _direct_name).write_text(_direct_source, encoding='utf-8')
        with _direct_zipfile(_direct_index) as _direct_archive:
            for _direct_name in ('mass.npy','offset.npy','mz.npy','weight.npy','identities.parquet'):
                _direct_archive.extract('lotus_pos/'+_direct_name, _direct_dir)
        _direct_sub.run([_direct_sys.executable, '-B', str(_direct_dir/'run.py'),
                         '--query', str(COMP/'test.parquet'), '--base', str(ROOT/'submission.csv'),
                         '--output', str(ROOT/'submission.csv'), '--lotus-pos', str(_direct_dir/'lotus_pos'),
                         '--ice-package', str(_direct_ice), '--ice-site', 'kaggle',
                         '--device', 'cuda:0', '--budget', '900', '--work', str(_direct_dir/'inference')],
                        check=True)
"""


def main():
    freeze = json.loads((HERE / "design_freeze.json").read_bytes())
    sources = {}
    for path in sorted((HERE / "runtime").glob("*.py")):
        assert sha256(path.read_bytes()).hexdigest() == freeze[path.relative_to(ROOT).as_posix()]
        sources[path.name] = path.read_text(encoding="utf-8")
        compile(sources[path.name], path.name, "exec")
    original_meta = json.loads((BASE / "kernel-metadata.json").read_bytes())
    baseline = (BASE / original_meta["code_file"]).read_bytes()
    assert sha256(baseline).hexdigest() == BASE_SHA
    notebook = json.loads(baseline)
    manifest = json.loads((ROOT/"exp01/competition_candidate/isdb_manifest.json").read_bytes())
    add = f"_direct_modules = {sources!r}\n_direct_expected_index = {manifest['sha256']!r}\n" + ADAPTER
    compile(add, "exp09_adapter", "exec")
    notebook["cells"].append(dict(cell_type="code", id="direct-iceberg-top5", source=add,
                                  execution_count=None, outputs=[], metadata={}))
    meta = dict(original_meta)
    meta.pop("id_no", None)
    meta.update(id="jarturo/" + NAME, title=NAME, code_file=NAME + ".ipynb",
                is_private=True, enable_internet=False)
    meta["dataset_sources"] = list(dict.fromkeys(meta["dataset_sources"] + [ICE, INDEX]))
    assert not any("parent-sim" in dataset for dataset in meta["dataset_sources"])
    out = HERE / "kernel" / NAME
    out.mkdir(parents=True, exist_ok=True)
    (out / meta["code_file"]).write_text(json.dumps(notebook, ensure_ascii=False, separators=(",", ":")),
                                        encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
