"""Build a private, offline evaluation notebook from the public CASMI 0.531 v1."""

import argparse
import ast
import base64
import hashlib
import json
import lzma
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "kaggle_v1"
PUBLIC_REF = "sanpier/casmi26-lb-0-531-neural-rank-1-swap/1"
PUBLIC_VERSION_ID = 379153727

BOOTSTRAP = '''
import hashlib, os
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

_replay_inputs = Path('/kaggle/input')
_panel_inputs = list(_replay_inputs.rglob('casmi_blind_panel.parquet'))
assert len(_panel_inputs) == 1, _panel_inputs
_panel = _panel_inputs[0]
_panel_manifest = __import__('json').loads(_panel.with_name('blind_manifest.json').read_text())
assert hashlib.sha256(_panel.read_bytes()).hexdigest() == _panel_manifest['sha256']
_train = [p for p in _replay_inputs.rglob('train.parquet')
          if all(f in p.parent.as_posix().lower() for f in ('enveda-casmi26', 'mass-spectra'))]
assert len(_train) == 1, _train
_replay_data = Path('/kaggle/working/private_panel')
_replay_data.mkdir(exist_ok=False)
_replay_data.joinpath('test.parquet').symlink_to(_panel)
_replay_data.joinpath('train.parquet').symlink_to(_train[0])
_expected_columns = pq.ParquetFile(_train[0].with_name('test.parquet')).schema_arrow.names
assert pq.ParquetFile(_panel).schema_arrow.names == _expected_columns
_rows = pd.read_parquet(_panel, columns=['molecule_id', 'spectrum_id'])
assert _rows.spectrum_id.is_unique and len(_rows) == _panel_manifest['spectra']
assert _rows.molecule_id.str.fullmatch('BT_[0-9a-f]{20}').all()
_query_ids = sorted(_rows.molecule_id.unique())
assert len(_query_ids) == _panel_manifest['molecules'] and len(_query_ids) >= 30
pd.DataFrame({'molecule_id': _query_ids, 'smiles': ''}).to_csv(_replay_data / 'sample_submission.csv', index=False)
os.environ['CASMI_BLIND_COMP'] = str(_replay_data)
os.environ['CASMI_TEST_PATH'] = str(_replay_data / 'test.parquet')
os.environ['CASMI_SAMPLE_PATH'] = str(_replay_data / 'sample_submission.csv')
print('EXTERNAL BLIND PANEL', _panel_manifest['sha256'], len(_query_ids), len(_rows), flush=True)
'''

PRE_SWAP = '''
from pathlib import Path as _replay_path
import shutil as _replay_shutil
assert IS_RERUN and RUN_PIPELINE and PIPELINE_DONE
_replay_shutil.copyfile(_replay_path('/kaggle/working/submission.csv'),
                        _replay_path('/kaggle/working/replay_before_rank1.csv'))
'''

POSTFLIGHT = '''
import hashlib as _r_hash, json as _r_json, shutil as _r_copy
from pathlib import Path as _r_path
import pandas as _r_pd

_r_root = _r_path('/kaggle/working')
_r_comp = _r_path(os.environ['CASMI_BLIND_COMP'])
_r_scan = _r_pd.read_parquet(_r_comp / 'test.parquet', columns=['molecule_id', 'adduct', 'ionization_mode'])
_r_ids = set(_r_scan.molecule_id)
assert IS_RERUN and RUN_PIPELINE and PIPELINE_DONE and set(SAMPLE_IDS) == _r_ids and len(_r_ids) >= 30
_r_result = _r_pd.read_csv(_r_root / 'submission.csv', dtype=str, keep_default_na=False)
assert list(_r_result.columns) == ['molecule_id', 'smiles']
assert _r_result.molecule_id.is_unique and set(_r_result.molecule_id) == _r_ids
_r_before = _r_pd.read_csv(_r_root / 'replay_before_rank1.csv', dtype=str, keep_default_na=False)
assert list(_r_result.molecule_id) == list(_r_before.molecule_id)
_r_sizes = {i: len(s.split(';')) if s else 0 for i, s in _r_result.itertuples(index=False)}
assert all(n <= 25 for n in _r_sizes.values())
_r_receipt = _r_json.loads((_r_root / 'execution_receipt.json').read_text())
assert _r_receipt['is_full_run'] and _r_receipt['processed_molecules'] == len(_r_ids), _r_receipt
_r_c2 = _r_json.loads((_r_root / 'c2a_real_audit.json').read_text())
assert _r_c2['rerun'] and _r_c2['molecules'] == len(_r_ids), _r_c2
assert not str(_r_c2.get('reason')).startswith('error:'), _r_c2
_r_state = globals().get('_C2_E160_STATE', {})
assert _r_state.get('_audit', {}).get('status') == 'applied', _r_state.get('_audit')
_r_members = ('_v10_out', '_v9_out', '_cp_out', '_v11_out', '_ice_out', '_gl_out')
_r_cover = {k.strip('_'): sorted(str(m) for m, scores in _r_state.get(k, {}).items()
                                 if isinstance(scores, dict) and any(v is not None for v in scores.values()))
            for k in _r_members}
_r_phys_eligible = {str(k): len(v) for k, v in _r_state.get('_ice_cands_by_mid', {}).items()}
assert len(_r_cover['ice_out']) == _r_state['_audit']['n_ice_scored']
assert len(_r_cover['gl_out']) == _r_state['_audit']['n_gl_scored']
_r_bad = [m for m, s in _r_result.itertuples(index=False) if not s or s == 'CCO']
_r_copy.copyfile(_r_root / 'submission.csv', _r_root / 'replay_ranked.csv')
_r_audit = dict(upstream='sanpier/casmi26-lb-0-531-neural-rank-1-swap/1', script_version_id=379153727,
                query_sha=_r_hash.sha256((_r_comp / 'test.parquet').read_bytes()).hexdigest(),
                final_sha=_r_hash.sha256((_r_root / 'replay_ranked.csv').read_bytes()).hexdigest(),
                molecules=len(_r_ids), spectra=len(_r_scan), stages=STAGES,
                active=len(_r_ids) - len(_r_bad), empty_or_placeholder=_r_bad, lengths=_r_sizes,
                rerun=True, competition_submission=False, c2=_r_c2,
                e160=_r_state['_audit'], physical_and_neural_members=_r_cover,
                physical_candidates_by_query=_r_phys_eligible)
(_r_root / 'replay_audit.json').write_text(_r_json.dumps(_r_audit, indent=2, default=str))
print('EXTERNAL REPLAY COMPLETE', len(_r_ids), len(_r_bad), _r_audit['final_sha'], flush=True)
'''


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Could not uniquely identify source expression {old}")
    return source.replace(old, new, 1)


def inner_cell(source):
    encoded = re.search(r"b85decode\(('.*?')\)\)", source).group(1)
    data = lzma.decompress(base64.b85decode(ast.literal_eval(encoded)))
    if sha256(data) not in source:
        raise ValueError("Embedded upstream source has a digest mismatch")
    return data.decode(), encoded


def edit_outer(cell, edit):
    source = cell["source"]
    if not source.startswith("# Upstream V66AG code cell "):
        cell["source"] = edit(source)
        return
    original, encoded = inner_cell(source)
    updated = edit(original).encode()
    packed = repr(base64.b85encode(lzma.compress(updated)).decode())
    cell["source"] = replace_once(replace_once(source, encoded, packed), sha256(original.encode()), sha256(updated))


def patch_frozen(source):
    assignments = {a.targets[0].id: a.value for a in ast.parse(source).body
                   if isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Name)
                   and a.targets[0].id in {"FROZEN_B64", "FROZEN_SHA256"}}
    literal = ast.get_source_segment(source, assignments["FROZEN_B64"])
    frozen = base64.b64decode(ast.literal_eval(literal))
    assert sha256(frozen) == ast.literal_eval(assignments["FROZEN_SHA256"])
    notebook = json.loads(frozen)
    cells = notebook["cells"]

    def patch(index, old, new):
        s = replace_once("".join(cells[index]["source"]), old, new)
        cells[index]["source"] = s.splitlines(keepends=True)

    patch(26, "COMP = os.path.dirname(find('test.parquet'))", "COMP = os.environ['CASMI_BLIND_COMP']")
    patch(28, "assert comp in {f'/kaggle/input/{slug}', f'/kaggle/input/competitions/{slug}'}",
          "assert comp == os.environ['CASMI_BLIND_COMP']\n"
          "    assert os.path.realpath(os.path.join(comp,'train.parquet')) in {"
          "f'/kaggle/input/{slug}/train.parquet', f'/kaggle/input/competitions/{slug}/train.parquet'}"
          " or slug.lower() in os.path.realpath(os.path.join(comp, 'train.parquet')).lower()")
    patch(39, "BASE_TAIL_CANDIDATES = {str(k): list(v[0]) for k, v in BASE.items()}",
          "BASE_TAIL_CANDIDATES = {str(k): list(v[0]) for k, v in BASE.items()}\n"
          "json.dump({str(k): {'smiles': v[0], 'key': list(map(str,v[1])), 'library_max': v[2]} for k,v in BASE.items()},"
          " open('/kaggle/working/replay_engine1_prephysical.json', 'w'), default=float)")
    payload = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode()
    return replace_once(replace_once(source, literal, repr(base64.b64encode(payload).decode())),
                        sha256(frozen), sha256(payload))


def new_code(source):
    return dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=source)


def build(output, panel_dataset, kernel):
    metadata = json.loads((UPSTREAM / "kernel-metadata.json").read_text(encoding="utf-8"))
    original = UPSTREAM / metadata["code_file"]
    notebook = json.loads(original.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    assert len(cells) == 41
    def panel_comp(source):
        return replace_once(source, "if (COMP / 'test.parquet').is_file():",
                            "COMP = Path(os.environ['CASMI_BLIND_COMP'])\nif (COMP / 'test.parquet').is_file():")

    edit_outer(cells[2], panel_comp)
    edit_outer(cells[6], patch_frozen)
    for offset, old, new in [
        (14, "    if not tp and os.path.exists(", "    tp = [str(COMP / 'test.parquet')]\n    if not tp and os.path.exists("),
        (15, "        if not test_files or not train_files:", "        test_files = [COMP / 'test.parquet']\n        if not test_files or not train_files:"),
        (16, "    if not tp:", "    tp = [str(COMP / 'test.parquet')]\n    if not tp:"),
        (17, "  if not test_paths and os.path.exists(", "  test_paths = [str(COMP / 'test.parquet')]\n  if not test_paths and os.path.exists("),
    ]:
        edit_outer(cells[offset], lambda s, old=old, new=new: replace_once(s, old, new))
    cells.insert(39, new_code(PRE_SWAP))
    cells.insert(1, new_code(BOOTSTRAP))
    cells.append(new_code(POSTFLIGHT))
    for i, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            source = cell["source"]
            compile(inner_cell(source)[0] if source.startswith("# Upstream V66AG code cell ") else source,
                    f"cell-{i+1}", "exec")
    metadata.pop("id_no", None)
    metadata.update(id=kernel, title=kernel.split("/", 1)[1], code_file="private_replay.ipynb",
                    is_private=True, enable_internet=False,
                    dataset_sources=[*metadata["dataset_sources"], panel_dataset])
    output.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(notebook, ensure_ascii=False, separators=(",", ":")).encode()
    (output / metadata["code_file"]).write_bytes(rendered)
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(upstream=PUBLIC_REF, script_version_id=PUBLIC_VERSION_ID,
                          original_sha256=sha256(original.read_bytes()), private_sha256=sha256(rendered),
                          source_bytes=len(rendered), inputs=len(metadata["dataset_sources"]), cells=len(cells))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--panel-dataset", required=True)
    parser.add_argument("--kernel", required=True)
    args = parser.parse_args()
    build(args.output, args.panel_dataset, args.kernel)
