"""Fetch the small outputs of a finished probe notebook (submission files, audits, reports, log) and validate the
submission against the compliant control.  Read-only towards Kaggle; nothing is submitted.

    .venv\\Scripts\\python.exe -I -X utf8 submissions\\hr_exactmass_0495\\fetch_probe.py SLUG DEST_NAME
The notebook output holds thousands of library files, so the listing is paged and filtered by name.
"""
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KAGGLE = ROOT / '.venv' / 'Scripts' / 'kaggle.exe'
PAT = r'^(submission[^/]*\.csv|[^/]*_audit\.json|[^/]*_report\.json|merge_report\.json|casmi26[^/]*\.log|gen_insert_out\.jsonl|gen_worker[^/]*\.log)$'


def main():
    slug, name = sys.argv[1], sys.argv[2]
    dest = HERE / 'kaggle_out' / name
    dest.mkdir(parents=True, exist_ok=True)
    tok, pages = None, 0
    while True:
        cmd = [str(KAGGLE), 'kernels', 'output', slug, '-p', str(dest), '--file-pattern', PAT, '--page-size', '200']
        if tok:
            cmd += ['--page-token', tok]
        p = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', env={**__import__('os').environ, 'PYTHONUTF8': '1'})
        out = p.stdout + p.stderr
        pages += 1
        if '429' in out:
            time.sleep(60)
            continue
        m = re.search(r'[Nn]ext [Pp]age [Tt]oken *= *(\S+)', out)
        if not m or pages > 80:
            break
        tok = m.group(1)
        time.sleep(1)
    new = dest / 'submission.csv'
    assert new.exists(), f'submission.csv not downloaded ({pages} pages)'
    ctl = HERE / 'kaggle_out' / 'c_base_0501_v1'
    s = pd.read_csv(new, dtype=str, keep_default_na=False)
    c = pd.read_csv(ctl / 'submission.csv', dtype=str, keep_default_na=False)
    t = pd.read_csv(ROOT / 'data' / 'sample_submission.csv', dtype=str, keep_default_na=False)
    n = s.smiles.str.split(';').str.len()
    rep = dict(slug=slug, pages=pages, columns_ok=list(s.columns) == ['molecule_id', 'smiles'], rows=int(len(s)), unique_ids=int(s.molecule_id.nunique()),
               ids_equal_sample=set(s.molecule_id) == set(t.molecule_id), empty_lists=int((s.smiles == '').sum()), max_candidates=int(n.max()))
    m = s.merge(c, on='molecule_id', suffixes=('_new', '_ctl'))
    rep['identical_rows_vs_control'] = int((m.smiles_new == m.smiles_ctl).sum())
    rep['same_candidate_sets'] = int((m.smiles_new.map(lambda x: sorted(x.split(';'))) == m.smiles_ctl.map(lambda x: sorted(x.split(';')))).sum())
    rep['same_leader'] = int((m.smiles_new.str.split(';').str[0] == m.smiles_ctl.str.split(';').str[0]).sum())
    for f in ('fm_tail_report.json', 'mist_vote_report.json', 'gen_insert_report.json'):
        if (dest / f).exists():
            rep[f] = json.loads((dest / f).read_text(encoding='utf-8'))
    pre = [x for x in ('submission_pre_fmtail.csv',) if (dest / x).exists()]
    if pre and (ctl / 'submission_pre_npx.csv').exists():
        a = pd.read_csv(dest / pre[0], dtype=str, keep_default_na=False)
        b = pd.read_csv(ctl / 'submission_pre_npx.csv', dtype=str, keep_default_na=False)
        q = a.merge(b, on='molecule_id', suffixes=('_a', '_b'))
        rep['input_equals_control_before_npx'] = int((q.smiles_a == q.smiles_b).sum())
    if (dest / 'submission_pre_mist.csv').exists():          # the MIST cell is the last one: its input must be the control's final list
        a = pd.read_csv(dest / 'submission_pre_mist.csv', dtype=str, keep_default_na=False)
        q = a.merge(c, on='molecule_id', suffixes=('_a', '_b'))
        rep['mist_input_equals_control_final'] = int((q.smiles_a == q.smiles_b).sum())
        rep['mist_input_rows'] = int(len(a))
    if (dest / 'submission_pre_gen.csv').exists():           # the GEN cell is the last one: its input must be the control's final list
        a = pd.read_csv(dest / 'submission_pre_gen.csv', dtype=str, keep_default_na=False)
        q = a.merge(c, on='molecule_id', suffixes=('_a', '_b'))
        rep['gen_input_equals_control_final'] = int((q.smiles_a == q.smiles_b).sum())
    rep['csv_sha256'] = hashlib.sha256(new.read_bytes()).hexdigest()
    logs = list(dest.glob('casmi26*.log'))
    if logs:
        try:
            j = json.loads(logs[0].read_text(encoding='utf-8', errors='replace'))
            rep['run_seconds'] = round(j[-1].get('time', 0), 1)
            txt = ''.join(e.get('data', '') for e in j if isinstance(e, dict))
            rep['log_lines'] = [l[:240] for l in txt.splitlines() if 'FM_TAIL' in l or 'MIST_VOTE' in l or 'GEN_INSERT' in l or 'ice_rerank: ICE' in l or 'compliance: excluded' in l]
        except Exception as e:
            rep['log_error'] = repr(e)[:100]
    (dest / 'PROBE_CHECK.json').write_text(json.dumps(rep, indent=1), encoding='utf-8')
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
