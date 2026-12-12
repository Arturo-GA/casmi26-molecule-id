"""EXP102: build B' = no STRAT + MASS-TOP8 + Codex's popularity+fragment cell, hardened.

Codex's cell as written is not safe in a kernel: it can raise (raw() on an unparseable SMILES, the
rglob that demands exactly one popularity resource), it rewrites submission.csv in place with os.replace
and no backup, and it has no time limit. Any exception there would leave the kernel in ERROR and we would
get NO submission at all - losing the run, not just the experiment.

So the cell goes in unchanged in its logic, but wrapped:
  1. submission.csv is copied to submission_pre_codex.csv first;
  2. a time guard skips the whole thing if too little of the Kaggle budget is left;
  3. any exception prints a traceback and restores the copy;
  4. afterwards the file is validated with cell 13's own assertions, and on any failure the copy is
     restored - so the worst case is exactly the B we would have submitted anyway.

The sealed pipeline and its sha256 assertions are untouched; this only appends a cell.
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE_NB = HERE / 'kernels/nostrat_mt8/casmi26-0529-nostrat-mt8.ipynb'
CODEX_NB = Path(r'C:\Users\MSI\Documents\KAGGLE\CASMI\investigacion\codex\laboratorio\final_fragmentos_isomeros.ipynb')
DEST = HERE / 'kernels/bprime'
SLUG = 'jarturo/casmi26-0529-bprime-codex'
NAME = 'casmi26-0529-bprime-codex'

WRAPPER = '''

# ── B': Codex's popularity + same-formula fragment reordering, guarded ───────────────────────────────
# The logic above is Codex's, unchanged. Everything below exists so that a failure here can never cost
# us the submission: the previous file is kept, restored on any error, and the result is validated with
# the same assertions as cell 13.
import shutil as _sh, traceback as _tb, time as _t
_bp_src = ROOT / 'submission.csv'
_bp_keep = ROOT / 'submission_pre_codex.csv'
_bp_report = {'status': 'not_run'}
try:
    _sh.copy2(_bp_src, _bp_keep)
    _bp_left = max(0, int(8.65 * 3600 - (_t.time() - NB_T0)))
    if _bp_left < 900:
        _bp_report = {'status': 'skipped_low_runtime', 'seconds_remaining': _bp_left}
    else:
        _t0 = _t.time()
        aplicar(Path('/kaggle/working'), Path('/kaggle/input'), Path(COMP) / 'test.parquet',
                'documentacion_tier')
        _bp_report = {'status': 'applied', 'seconds': round(_t.time() - _t0, 1)}
except Exception as _exc:
    _tb.print_exc()
    _sh.copy2(_bp_keep, _bp_src)
    _bp_report = {'status': 'restored_after_error', 'exception': repr(_exc)}

try:
    _f = pd.read_csv(_bp_src, dtype=str, keep_default_na=False)
    assert list(_f.columns) == ['molecule_id', 'smiles']
    assert _f.molecule_id.tolist() == SAMPLE_IDS and _f.molecule_id.is_unique
    assert _f.smiles.str.split(';').map(len).between(1, 25).all()
    assert _f.smiles.str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
    _bp_report['validated'] = True
except Exception as _exc:
    _tb.print_exc()
    _sh.copy2(_bp_keep, _bp_src)
    _bp_report = {'status': 'restored_after_failed_validation', 'exception': repr(_exc)}

_chg = 0
try:
    _a = pd.read_csv(_bp_keep, dtype=str, keep_default_na=False)
    _b = pd.read_csv(_bp_src, dtype=str, keep_default_na=False)
    _m = _a.merge(_b, on='molecule_id', suffixes=('_pre', '_post'))
    _chg = int((_m.smiles_pre.str.split(';').str[0] != _m.smiles_post.str.split(';').str[0]).sum())
except Exception:
    pass
print("B' REPORT:", _bp_report, '| rank-1 changes vs the pre-cell file:', _chg)
'''


def main():
    nb = json.loads(BASE_NB.read_text(encoding='utf-8'))
    codex = json.loads(CODEX_NB.read_text(encoding='utf-8'))
    src = ''.join(codex['cells'][-1].get('source', ''))

    # drop Codex's own trailing call: the wrapper makes it, inside the guard
    lines = src.splitlines()
    assert lines[-1].startswith('aplicar('), lines[-1]
    body = '\n'.join(lines[:-1])
    assert 'def aplicar' in body and 'def score_group' in body

    cell = {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'source': body + WRAPPER}
    before = len(nb['cells'])
    nb['cells'].append(cell)
    DEST.mkdir(parents=True, exist_ok=True)
    out = DEST / f'{NAME}.ipynb'
    out.write_text(json.dumps(nb), encoding='utf-8')

    meta = json.loads((HERE / 'kernels/nostrat_mt8/kernel-metadata.json').read_text(encoding='utf-8'))
    meta['id'] = SLUG
    meta['title'] = NAME
    meta['code_file'] = f'{NAME}.ipynb'
    assert 'dmitriigluzdov/casmi26-pubchem-popularity-prior' in meta['dataset_sources'], \
        'the popularity dataset the cell needs is not attached'
    (DEST / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')

    # a BOM would make `kaggle kernels push` fail
    raw = (DEST / 'kernel-metadata.json').read_bytes()
    assert not raw.startswith(b'\xef\xbb\xbf')
    print(f'{before} cells + 1 = {len(nb["cells"])} | {out}')
    print(f'popularity dataset attached: yes | slug {SLUG}')


if __name__ == '__main__':
    main()
