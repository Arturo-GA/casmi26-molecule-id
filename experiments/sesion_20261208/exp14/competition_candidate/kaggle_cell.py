"""Notebook cell appended after the V66AG proof in the exact v1 base."""
from pathlib import Path as _exp14_path
from shutil import copyfile as _exp14_copy
from tempfile import TemporaryDirectory as _exp14_temp
from zipfile import ZipFile as _exp14_zip
import gc as _exp14_gc
import hashlib as _exp14_hashlib
import json as _exp14_json
import os as _exp14_os
import subprocess as _exp14_sub
import sys as _exp14_sys


def _exp14_digest(path):
    with path.open('rb') as handle:
        return _exp14_hashlib.file_digest(handle, 'sha256').hexdigest()


def _exp14_verify_members(folder):
    names = {path.relative_to(folder).as_posix() for path in folder.rglob('*') if path.is_file()}
    if names != set(_exp14_source_sha256):
        raise ValueError('Unexpected inference package members')
    for name, expected in _exp14_source_sha256.items():
        if _exp14_digest(folder / name) != expected:
            raise ValueError(f'Inference file failed integrity check: {name}')


def _exp14_inputs(input_root=_exp14_path('/kaggle/input')):
    options = sorted(input_root.rglob('casmi26_exp14_manifest.json'))
    if len(options) != 1:
        raise ValueError(f'Expected one Exp14 input package, found {len(options)}')
    folder = options[0].parent
    for name in ('casmi26_exp14_manifest.json', 'mist_msg_aug.ckpt', 'CREDITS.md'):
        if _exp14_digest(folder / name) != _exp14_mounted[name]:
            raise ValueError(f'Unexpected package member: {name}')
    expanded = folder / 'casmi26_exp14_inference'
    if expanded.is_dir():
        _exp14_verify_members(expanded)
    else:
        archive = folder / 'casmi26_exp14_inference.zip'
        if _exp14_digest(archive) != _exp14_mounted[archive.name]:
            raise ValueError('Unexpected inference archive')
    return folder


def _exp14_stage(bundle, scratch):
    source = scratch / 'source'
    source.mkdir()
    expanded = bundle / 'casmi26_exp14_inference'
    if expanded.is_dir():
        for name in _exp14_source_sha256:
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            _exp14_copy(expanded / name, target)
    else:
        with _exp14_zip(bundle / 'casmi26_exp14_inference.zip') as archive:
            if sorted(archive.namelist()) != sorted(_exp14_source_sha256):
                raise ValueError('Unexpected inference archive members')
            archive.extractall(source)
    _exp14_verify_members(source)
    return source


def _exp14_run(bundle, root, competition):
    import torch

    baseline = root / 'submission.csv'
    vt = root / 'vt_lists.json'
    query = competition / 'test.parquet'
    baseline_sha = _exp14_digest(baseline)
    proof = _exp14_json.loads((root / '000-v66ag-proof.json').read_bytes())
    if proof['sha256'] != baseline_sha:
        raise ValueError('The incumbent differs from the final v1 proof')
    if not vt.is_file():
        raise FileNotFoundError('The v1 rerun did not emit VT50')
    if _exp14_sys.version_info[:2] != (3, 13):
        raise RuntimeError('The staged wheel targets CPython 3.13')
    rdkit_name = 'rdkit-2026.3.3-cp313-cp313-manylinux_2_28_x86_64.whl'
    rdkit_wheels = sorted(_exp14_path('/kaggle/input').rglob(rdkit_name))
    preferred = [path for path in rdkit_wheels if path.parent.name == 'rdkit-2026-3-3-wheel'
                 and path.parent.parent.name == 'metric']
    if not rdkit_wheels:
        raise FileNotFoundError(rdkit_name)
    metric_wheel = preferred[0] if preferred else rdkit_wheels[0]
    _exp14_gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with _exp14_temp(prefix='exp14_', dir=root) as temp:
        scratch = _exp14_path(temp)
        source = _exp14_stage(bundle, scratch)
        h5py_wheel = source / 'h5py-3.16.0-cp313-cp313-manylinux_2_28_x86_64.whl'
        site = scratch / 'site'
        environment = dict(_exp14_os.environ, PYTHONNOUSERSITE='1', PIP_NO_INDEX='1',
                           PYTHONPATH=str(site), OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
        _exp14_sub.run([_exp14_sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                        '--no-index', '--no-deps', '--target', str(site), str(h5py_wheel), str(metric_wheel)],
                       check=True, env=environment, timeout=120)
        output, receipt_file = scratch / 'submission.csv', scratch / 'receipt.json'
        _exp14_sub.run([_exp14_sys.executable, '-B', str(source / 'run_exp14.py'),
                        '--query', str(query), '--base', str(baseline), '--vt', str(vt),
                        '--checkpoint', str(bundle / 'mist_msg_aug.ckpt'), '--output', str(output),
                        '--receipt', str(receipt_file), '--device', 'cuda:0' if torch.cuda.is_available() else 'cpu'],
                       check=True, env=environment, timeout=900)
        receipt = _exp14_json.loads(receipt_file.read_bytes())
        if (_exp14_digest(baseline) != baseline_sha or receipt['input_sha256']['base'] != baseline_sha
                or receipt['output_sha256'] != _exp14_digest(output) or receipt['max_candidates'] > 25):
            raise ValueError('Final list integrity check failed')
        receipt.update(status='applied' if receipt['changed_lists'] else 'no_proposal',
                       model_source=_exp14_mounted['mist_msg_aug.ckpt'], rdkit_wheel_sha256=_exp14_digest(metric_wheel))
        staged_receipt = scratch / 'final_receipt.json'
        staged_receipt.write_text(_exp14_json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        staged_receipt.replace(root / 'exp14_vt50_mist_receipt.json')
        if receipt['changed_lists']:
            output.replace(baseline)


_exp14_bundle = _exp14_inputs()
if IS_RERUN:
    if not RUN_PIPELINE or not PIPELINE_DONE:
        raise RuntimeError('Base v1 pipeline did not finish')
    try:
        _exp14_run(_exp14_bundle, _exp14_path(ROOT), _exp14_path(COMP))
    except Exception as _exp14_error:
        _exp14_receipt = dict(status='fallback_to_v1', error=repr(_exp14_error),
                              output_sha256=_exp14_digest(_exp14_path(ROOT) / 'submission.csv'))
        (_exp14_path(ROOT) / 'exp14_vt50_mist_receipt.json').write_text(
            _exp14_json.dumps(_exp14_receipt, indent=2) + '\n', encoding='utf-8')
        print('[exp14] fallback_to_v1', repr(_exp14_error), flush=True)
else:
    print('[exp14] Offline package and checkpoint verified', flush=True)
