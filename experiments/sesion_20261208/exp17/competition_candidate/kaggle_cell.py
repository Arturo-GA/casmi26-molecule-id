"""Final two-vote stage for exact v1, with a visible-data commit smoke."""
import gc as _exp17_gc
import json as _exp17_json
import os as _exp17_os
from pathlib import Path as _exp17_path
import subprocess as _exp17_sub
import sys as _exp17_sys
from tempfile import TemporaryDirectory as _exp17_temp
from time import monotonic as _exp17_time
from zipfile import ZipFile as _exp17_zip


def _exp17_one(input_root, filename):
    matches = sorted(input_root.rglob(filename))
    if len(matches) != 1:
        raise ValueError(f'Expected one {filename}, found {len(matches)}')
    return matches[0]


def _exp17_check(path, expected):
    if _exp14_digest(path) != expected:
        raise ValueError(f'Changed Exp17 input: {path.name}')


def _exp17_assets(input_root, stage):
    isdb = _exp17_one(input_root, 'casmi_isdb_lotus_v5.npz')
    _exp17_check(isdb, _exp17_isdb_sha)
    with _exp17_zip(isdb) as archive:
        for name, expected in _exp17_isdb_members.items():
            archive.extract(name, stage)
            _exp17_check(stage / name, expected)
    history = _exp17_one(input_root, 'par_smiles.json').parent
    for name, expected in _exp17_historical_ice.items():
        _exp17_check(history / name, expected)
    return history


def _exp17_smoke_query(query, base, stage):
    import pandas as pd

    visible = pd.read_parquet(query)
    incumbent = pd.read_csv(base, dtype=str, keep_default_na=False).set_index('molecule_id')
    eligible = visible[visible.adduct.eq('[M+H]+') & visible.precursor_mz.between(158.0073, 501.0072)]
    complete = incumbent[incumbent.smiles.map(lambda s: len(set(s.split(';'))) > 1)].index
    good = sorted(set(complete) & set(eligible.molecule_id))
    selected = good[:12] if good else sorted(set(eligible.molecule_id))[:12]
    if not selected:
        raise ValueError('Visible commit has no protonated smoke spectrum')
    out = stage / 'visible_queries.parquet'
    visible[visible.molecule_id.isin(selected)].to_parquet(out, index=False)
    return out


def _exp17_overlay(input_root, work, competition, rerun):
    import torch

    if _exp17_sys.version_info[:2] != (3, 13):
        raise RuntimeError('Exp17 offline Kaggle wheels target CPython 3.13')
    base = work / 'submission.csv'
    base_sha = _exp14_digest(base)
    proof = _exp17_json.loads((work / '000-v66ag-proof.json').read_bytes())
    if proof['sha256'] != base_sha:
        raise ValueError('The base differs from the final v1 proof')
    query = competition / 'test.parquet'
    expiry = _exp17_time() + 900
    _exp17_gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with _exp17_temp(prefix='exp17_', dir=work) as temp:
        stage = _exp17_path(temp)
        mist_bundle = _exp14_inputs(input_root)
        runtime = _exp14_stage(mist_bundle, stage)
        for name, source in _exp17_modules.items():
            path = runtime / name
            if path.is_file() and path.read_text(encoding='utf-8').replace('\r\n', '\n') != source:
                raise ValueError(f'Packaged module name conflict: {name}')
            path.write_text(source, encoding='utf-8')
        history = _exp17_assets(input_root, stage)
        wheel_name = 'rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl'
        wheels = sorted(input_root.rglob(wheel_name))
        preferred = [p for p in wheels if p.parent.name == 'rdkit-2026-3-3-wheel' and p.parent.parent.name == 'metric']
        if not wheels:
            raise FileNotFoundError(wheel_name)
        metric_wheel = preferred[0] if preferred else wheels[0]
        h5py_wheel = runtime / 'h5py-3.16.0-cp313-cp313-manylinux_2_28_x86_64.whl'
        site = stage / 'site'
        env = dict(_exp17_os.environ, PYTHONPATH=str(site), PYTHONNOUSERSITE='1', PIP_NO_INDEX='1',
                   NUMBA_CACHE_DIR=str(stage/'numba_cache'), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        _exp17_sub.run([_exp17_sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--no-index', '--no-deps', '--target', str(site), str(h5py_wheel), str(metric_wheel)],
                       check=True, env=env, timeout=120)
        if not rerun:
            query = _exp17_smoke_query(query, base, stage)
        output = stage / 'agreement'
        device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        cmd = [_exp17_sys.executable, '-B', str(runtime / 'two_vote.py'),
               '--query', str(query), '--lotus-pos', str(stage / 'lotus_pos'),
               '--lotus-neg', str(stage / 'lotus_neg'), '--historical-ice', str(history),
               '--checkpoint', str(mist_bundle / 'mist_msg_aug.ckpt'), '--device', device, '--output', str(output)]
        if rerun:
            cmd += ['--base', str(base)]
        _exp17_sub.run(cmd, check=True, env=env, timeout=max(1, expiry - _exp17_time()))
        report = _exp17_json.loads((output / 'receipt.json').read_bytes())
        if (report['query_sha256'] != _exp14_digest(query) or
                report['agreement_sha256'] != _exp14_digest(output / 'agreement.csv') or
                report['promotions_sha256'] != _exp14_digest(output / 'promotions.json') or
                _exp14_digest(base) != base_sha):
            raise ValueError('Candidate receipt no longer matches its inputs')
        if rerun and (report['base_sha256'] != base_sha or
                      report['output_sha256'] != _exp14_digest(output / 'submission.csv')):
            raise ValueError('Final submission differs from its receipt')
        report.update(status=('rerun_applied' if report['promotions'] else 'rerun_unchanged') if rerun else 'commit_smoke',
                      official_base_sha256=base_sha, metric_rdkit_wheel_sha256=_exp14_digest(metric_wheel),
                      isdb_sha256=_exp17_isdb_sha, historical_ice_sha256=_exp17_historical_ice)
        target = work / 'exp17_consensus_receipt.json'
        target.write_text(_exp17_json.dumps(report, indent=2) + '\n', encoding='utf-8')
        if rerun and report['promotions']:
            (output / 'submission.csv').replace(base)
        print('[exp17]', _exp17_json.dumps(report), flush=True)


if IS_RERUN and (not RUN_PIPELINE or not PIPELINE_DONE):
    raise RuntimeError('Base v1 pipeline did not finish')
try:
    _exp17_overlay(_exp17_path('/kaggle/input'), _exp17_path(ROOT), _exp17_path(COMP), IS_RERUN)
except Exception as _exp17_error:
    if not IS_RERUN:
        raise
    _exp17_fallback = dict(status='fallback_to_v1', error=repr(_exp17_error),
                           output_sha256=_exp14_digest(_exp17_path(ROOT) / 'submission.csv'))
    (_exp17_path(ROOT) / 'exp17_consensus_receipt.json').write_text(
        _exp17_json.dumps(_exp17_fallback, indent=2) + '\n', encoding='utf-8')
    print('[exp17] fallback_to_v1', repr(_exp17_error), flush=True)
