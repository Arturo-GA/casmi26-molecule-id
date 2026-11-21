"""Replay the shipped notebook's final scoring step on R94 and on the visible format example."""
import ast
from contextlib import redirect_stdout
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import rdBase

from build import ARCHIVE, CELL, HERE, NOTEBOOK, OUTER, PARENT, PUBLIC_SHA, ROOT, save, sha

sys.path.insert(0, str(ROOT / 'tools'))
from metric_key import metric_key, reciprocal_rank


RESULTS = ROOT / 'experiments/r94_external_promotions/results'
CACHE = ROOT / '.cache/r94_external'
REMOTE = CACHE / 'remote_v1'
VISIBLE = ROOT / 'research/r74_v589_audit/public_run'


def read(path):
    return json.loads(path.read_bytes())


def lists(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert frame.columns.tolist() == ['molecule_id', 'smiles']
    assert frame.molecule_id.is_unique and frame.molecule_id.str.len().min() > 0
    for sequence in frame.smiles.str.split(';'):
        assert 1 <= len(sequence) <= 25 and all(s.strip() for s in sequence)
    return frame.set_index('molecule_id').smiles


def scorer_and_modes():
    assert sha(PARENT) == PUBLIC_SHA
    notebook, original = read(NOTEBOOK), read(PARENT)
    cells = notebook['cells']
    assert len(cells) == len(original['cells'])
    changed = [i for i, (a, b) in enumerate(zip(cells, original['cells']))
               if a['cell_type'] == 'code' and a['source'] != b['source']]
    assert changed == [CELL]
    function = next(n for n in ast.parse(cells[CELL]['source']).body if isinstance(n, ast.FunctionDef))
    scope = {}
    exec(compile(ast.Module([function], []), str(NOTEBOOK), 'exec'), scope)
    names = {'COMMIT_MODE', 'TEST_SIGNATURE', 'IS_RERUN', 'RUN_PIPELINE'}
    assignments = [n for i in (5, 6) for n in ast.parse(cells[i]['source']).body
                   if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                   and n.targets[0].id in names]
    assert len(assignments) == len(names)
    mode = compile(ast.Module(assignments, []), str(NOTEBOOK), 'exec')
    visible_ids = pd.read_parquet(ROOT / 'data/test.parquet', columns=['spectrum_id']).spectrum_id.astype(str)
    for ids, flag, expected in [(visible_ids, '', False), (visible_ids, '1', True), (['other-test-id'], '', True)]:
        env = dict(os=os, hashlib=hashlib, _ids=ids)
        with patch.dict(os.environ, KAGGLE_IS_COMPETITION_RERUN=flag):
            exec(mode, env)
        assert env['COMMIT_MODE'] == 'fast' and env['RUN_PIPELINE'] is expected
    return scope[function.name]


def attach_libraries(inputs):
    mounts = ROOT / '.cache/r80_polarity/recovery_v1/mounts'
    sources = read(ROOT / 'experiments/r80_v589_polarity/recovery_v1.json')['sources']
    for slug, manifest in sources.items():
        name = slug.split('/')[1]
        folder = inputs / name
        folder.mkdir(parents=True)
        for filename, digest in manifest['sha256'].items():
            src = mounts / name / filename
            assert sha(src) == digest, filename
            (folder / filename).hardlink_to(src)


def run_overlay(entry, inputs, work, base):
    work.mkdir(exist_ok=True)
    shutil.copyfile(base, work / 'submission.csv')
    log = io.StringIO()
    with redirect_stdout(log):
        entry(str(work), str(inputs))
    output = log.getvalue()
    for marker in ('Loaded 200724 reference spectra from Source A', 'Total references after Source B: 324884',
                   'SUCCESS:', 'TAU=0.9, K=4'):
        assert marker in output, output
    assert 'loading error' not in output
    assert sha(base) == sha(work / 'submission_pre_apex_extlib.csv')
    audit = read(work / 'apex_extlib_audit.json')
    audit.pop('elapsed_s')
    return lists(work / 'submission.csv'), audit


def replay_panel(entry, inputs, work):
    receipt, ranks = read(RESULTS / 'core_receipt.json'), read(RESULTS / 'complete_rank_checks.json')
    base_file = REMOTE / 'r94_base.csv'
    paired_file = RESULTS / 'comparacion_lider_por_consulta.csv'
    policy_file = CACHE / 'dual_policy.json'
    assert sha(base_file) == ranks['base'] == receipt['base'] and receipt['v589'] == PUBLIC_SHA
    assert sha(paired_file) == ranks['paired'] and ranks['rdkit'] == rdBase.rdkitVersion == '2026.03.3'
    assert sha(policy_file) == read(RESULTS / 'dual_policy_lock.json')['predictions']
    base, policy = lists(base_file), read(policy_file)
    paired = pd.read_csv(paired_file).query("stage == 'dual' and mode == 'open'").set_index('query')
    assert set(base.index) == set(paired.index) == set(policy)
    query = pd.read_parquet(CACHE / 'queries.parquet')
    query = query[query.molecule_id.isin(base.index)]
    assert query.molecule_id.nunique() == len(base) == 136 and len(query) == 552
    query.to_parquet(inputs / 'test.parquet', index=False)
    work.mkdir()
    evidence = REMOTE / 'frozen_candidate_evidence.parquet'
    shutil.copyfile(evidence, work / evidence.name)
    conf = pd.read_parquet(evidence, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.first()
    assert set(conf.index) == set(base.index)
    after, audit = run_overlay(entry, inputs, work, base_file)
    assert after.index.equals(base.index)
    key = lru_cache(maxsize=None)(metric_key)
    scored, accepted = {}, 0
    for mid, line in after.items():
        action = policy[mid]['open']
        expected = base[mid].split(';')
        if action['strict'] and conf[mid] < .90:
            chosen = action['smiles']
            expected = ([chosen] + [s for s in expected if s != chosen])[:25]
            accepted += 1
        assert line.split(';') == expected, mid
        rr = reciprocal_rank([key(s) for s in line.split(';')], paired.at[mid, 'key'])
        rank = int(round(1 / rr)) if rr else 0
        assert rank == paired.at[mid, 'strict'], mid
        scored[mid] = rr
    assert audit == dict(molecules=len(base), hits=accepted, promoted=int((after != base).sum()))
    score = pd.Series(scored).reindex(paired.index)
    before = (1 / paired.native.replace(0, np.nan)).fillna(0)
    outcomes = dict(n=len(score), top1=int((score == 1).sum()), top25=int((score > 0).sum()),
                    mrr=float(score.mean()), delta=float((score - before).mean()),
                    gained_top1=int(((score == 1) & (before < 1)).sum()),
                    lost_top1=int(((score < 1) & (before == 1)).sum()))
    archived = read(RESULTS / 'metrics.json')['arms']['dual']['open']['all']['strict']
    assert all(np.isclose(value, archived[k], rtol=0, atol=1e-13) for k, value in outcomes.items())
    return dict(**outcomes, paired_ci95_r94=archived['ci95'], v589_mrr=float(before.mean()),
                v589_top1=int((before == 1).sum()), acquisitions=len(query), exact_ranked_lists=len(after),
                sources_of_top1_gains=paired.loc[(score == 1) & (before < 1), 'source'].value_counts().to_dict(),
                overlay=audit, input_list_sha256=sha(base_file), evidence_sha256=sha(evidence))


def verify():
    with ZipFile(ARCHIVE) as bundle:
        assert bundle.namelist() == [NOTEBOOK.name, OUTER.name]
        for path in (NOTEBOOK, OUTER):
            assert bundle.read(path.name) == path.read_bytes()
    entry = scorer_and_modes()
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        temp = Path(tmp)
        inputs = temp / 'inputs'
        attach_libraries(inputs)
        print('Replaying the 136 R94 lists with both full reference libraries.', flush=True)
        panel = replay_panel(entry, inputs, temp / 'holdout')
        print('R94 matched. Checking the 400 visible example rows.', flush=True)
        shutil.copyfile(ROOT / 'data/test.parquet', inputs / 'test.parquet')
        visible, audit = run_overlay(entry, inputs, temp / 'visible', VISIBLE / 'submission_pre_apex_extlib.csv')
        sample = lists(ROOT / 'data/sample_submission.csv')
        assert visible.index.equals(sample.index) and visible.equals(lists(VISIBLE / 'submission.csv'))
        assert audit == dict(molecules=400, hits=0, promoted=0)
    save(HERE / 'verification.json', dict(notebook_sha256=sha(NOTEBOOK), metadata_sha256=sha(OUTER), zip_sha256=sha(ARCHIVE),
         upstream_v589_sha256=PUBLIC_SHA, changed_code_cell_zero_based=CELL, rdkit=rdBase.rdkitVersion,
         reference_spectra=324884, r94=panel, visible_format_example=audit,
         scoring_mode_checks=['visible fast path', 'Kaggle rerun flag', 'different test signature'],
         hidden_score_measured=False))
    print('Both replays passed.', flush=True)


if __name__ == '__main__':
    verify()
