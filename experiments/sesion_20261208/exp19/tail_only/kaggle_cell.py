"""Apply Exp19 after the unchanged public v1 and keep a private audit receipt."""

import gc as _fresh_gc
from hashlib import file_digest as _fresh_file_digest
import json as _fresh_json
import os as _fresh_os
from pathlib import Path as _fresh_path
import subprocess as _fresh_proc
import sys as _fresh_sys
from tempfile import TemporaryDirectory as _fresh_temp
from time import time as _fresh_now
from zipfile import ZipFile as _fresh_zip


def _fresh_digest(path):
    with path.open('rb') as handle:
        return _fresh_file_digest(handle, 'sha256').hexdigest()


def _fresh_one(root, name):
    paths = sorted(root.rglob(name))
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one mounted file {name}, found {len(paths)}')
    return paths[0]


def _fresh_visible(query, base, stage):
    import pandas as pd
    data = pd.read_parquet(query)
    ranking = pd.read_csv(base, keep_default_na=False, dtype=str)
    active = set(ranking.loc[ranking.smiles.ne('CCO') & ranking.smiles.ne(''), 'molecule_id'])
    eligible = sorted(active & set(data.loc[data.adduct.eq('[M+H]+'), 'molecule_id']))
    if not eligible:
        raise ValueError('No active protonated queries in the visible smoke')
    chosen = set(eligible[:12])
    query_path, base_path = stage / 'smoke.parquet', stage / 'smoke.csv'
    data[data.molecule_id.isin(chosen)].to_parquet(query_path, index=False)
    ranking[ranking.molecule_id.isin(chosen)].to_csv(base_path, index=False)
    return query_path, base_path


def _fresh_run(work, comp, rerun):
    import torch

    base = work / 'submission.csv'
    base_sha = _fresh_digest(base)
    proof = _fresh_json.loads((work / '000-v66ag-proof.json').read_bytes())
    if proof['sha256'] != base_sha:
        raise ValueError('Exp19 input differs from the exact v1 proof')
    budget = min(7200.0, 32100.0 - (_fresh_now() - NB_T0)) if rerun else 900.0
    if budget <= 120:
        return dict(status='insufficient_session_budget', official_base_sha256=base_sha,
                    output_sha256=base_sha, available_seconds=round(budget, 2))
    assets = _fresh_path('/kaggle/input')
    source = _fresh_one(assets, 'casmi_isdb_lotus_v5.npz')
    if _fresh_digest(source) != _fresh_index_sha256:
        raise ValueError('Unexpected ISDB v5 archive')
    ice_package = _fresh_one(assets, 'ice_runner.py').parent
    structures = _fresh_one(assets, 'par_smiles.json').parent
    for name, expected in _fresh_structure_hashes.items():
        if _fresh_digest(structures / name) != expected:
            raise ValueError(f'ICEBERG parent metadata changed: {name}')
    _fresh_gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with _fresh_temp(prefix='exp19_', dir=work) as temporary:
        stage = _fresh_path(temporary)
        module_paths = {'source': stage, 'mass': stage / 'kaggle'}
        module_paths['mass'].mkdir()
        for name, content in _fresh_modules.items():
            key = 'mass' if name == 'casmi26_retrieval.py' else 'source'
            (module_paths[key] / name).write_text(content, encoding='utf-8')
        with _fresh_zip(source) as archive:
            for name, expected in _fresh_isdb_hashes.items():
                archive.extract(name, stage)
                if _fresh_digest(stage / name) != expected:
                    raise ValueError(f'Unexpected ISDB v5 member: {name}')
        query = comp / 'test.parquet'
        local_base = base
        if not rerun:
            query, local_base = _fresh_visible(query, base, stage)
        output = stage / 'results'
        env = dict(_fresh_os.environ, NUMBA_CACHE_DIR=str(stage / 'numba_cache'), PIP_NO_INDEX='1',
                   PYTHONHASHSEED='0', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        if rerun:
            budget = min(budget, 32100.0 - (_fresh_now() - NB_T0))
        if budget <= 120:
            return dict(status='insufficient_session_budget', official_base_sha256=base_sha,
                        output_sha256=base_sha, available_seconds=round(budget, 2))
        args = [_fresh_sys.executable, '-B', str(stage / 'runtime.py'), '--query', str(query),
                         '--base', str(local_base), '--lotus', str(stage), '--repo', str(stage),
                         '--ice-structure-data', str(structures), '--ice-package', str(ice_package),
                         '--site', 'kaggle', '--output', str(output), '--budget', str(budget)]
        if _fresh_with_tail:
            args.extend(['--tail', '--no-head'])
        _fresh_proc.run(args, check=True, timeout=budget + 60.0, env=env)
        report = _fresh_json.loads((output / 'receipt.json').read_bytes())
        if (report['query_sha256'] != _fresh_digest(query) or report['base_sha256'] != _fresh_digest(local_base)
                or report['output_sha256'] != _fresh_digest(output / 'submission.csv')
                or report['promotions_sha256'] != _fresh_digest(output / 'promotions.json')
                or _fresh_digest(base) != base_sha):
            raise ValueError('Exp19 provenance failed before writing the official answer')
        if rerun and report['changed']:
            (output / 'submission.csv').replace(base)
        report.update(status='rerun_applied' if rerun and report['changed'] else 'rerun_unchanged' if rerun else 'commit_smoke',
                      official_base_sha256=base_sha, official_output_sha256=_fresh_digest(base),
                      isdb_sha256=_fresh_index_sha256, parent_metadata_sha256=_fresh_structure_hashes,
                      additional_budget_seconds=round(budget, 2))
        return report


if IS_RERUN and (not RUN_PIPELINE or not PIPELINE_DONE):
    raise RuntimeError('The exact v1 base did not finish')
try:
    _fresh_result = _fresh_run(_fresh_path(ROOT), _fresh_path(COMP), IS_RERUN)
except Exception as _fresh_error:
    if not IS_RERUN:
        raise
    _fresh_result = dict(status='fallback_to_v1', error=repr(_fresh_error),
                         official_output_sha256=_fresh_digest(_fresh_path(ROOT) / 'submission.csv'))
(_fresh_path(ROOT) / 'exp19_receipt.json').write_text(_fresh_json.dumps(_fresh_result, indent=2) + '\n')
print('[exp19]', _fresh_json.dumps(_fresh_result), flush=True)
