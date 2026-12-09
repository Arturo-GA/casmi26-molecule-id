"""Run the one FRNet overlay after the original .531 notebook writes submission.csv."""

import csv as _fh_csv
import hashlib as _fh_hashlib
import json as _fh_json
import os as _fh_os
from pathlib import Path as _fh_Path
from time import time as _fh_time

import numpy as _fh_np
import pandas as _fh_pd
import torch as _fh_torch


def _fh_sha(path):
    with path.open('rb') as handle:
        return _fh_hashlib.file_digest(handle, 'sha256').hexdigest()


def _fh_asset(inputs, fname, expected):
    paths = [inputs / 'datasets/dmitriigluzdov/casmi26-natural-product-knowledge-table' / fname,
             inputs / 'casmi26-natural-product-knowledge-table' / fname]
    paths.extend(sorted(inputs.rglob(fname)))
    for path in dict.fromkeys(paths):
        if path.is_file() and _fh_sha(path) == expected:
            return path
    raise FileNotFoundError(f'Pinned data not found: {fname}')


def _fh_write(target, result, read_lists):
    if any(len(s.split(';')) > 25 for s in result.values()):
        raise ValueError('At most 25 candidates are allowed')
    stage = target.with_suffix('.frnet.partial')
    with stage.open('w', encoding='utf-8', newline='') as handle:
        out = _fh_csv.writer(handle)
        out.writerow(['molecule_id', 'smiles'])
        out.writerows(result.items())
    if read_lists(stage) != result:
        raise ValueError('FRNet output round-trip mismatch')
    _fh_os.replace(stage, target)


def _fh_run(root, comp, rerun, pipeline_done, notebook_start, inputs=_fh_Path('/kaggle/input')):
    started = _fh_time()
    target = root / 'submission.csv'
    receipt = {'mode': 'hidden' if rerun else 'visible-smoke', 'input_sha256': _fh_sha(target), 'status': 'started'}
    old_threads = _fh_torch.get_num_threads()
    try:
        _fh_torch.set_num_threads(4)
        local = {'np': _fh_np, 'pd': _fh_pd}
        exec(compile(_FH_SCORING_SOURCE, 'frnet_published_head', 'exec'), local)
        identity = {}
        exec(compile(_FH_METRIC_SOURCE, 'frnet_official_metric_key', 'exec'), identity)
        policy = {'np': _fh_np}
        exec(compile(_FH_POLICY_SOURCE, 'frnet_exact_policy_adapter', 'exec'), policy)
        cfg = _FH_CONFIG
        asset = local['_f3_find_assets'](inputs)
        ff, net, _ = local['_f3_load'](asset)
        grade = policy['scorer'](local, ff, net)
        lot = _fh_asset(inputs, 'natural_products.parquet', cfg['knowledge_sha'])
        docs = local['knowledge'](_fh_pd.read_parquet(lot, columns=['scorer_key', 'kingdoms', 'n_organisms', 'n_references']))
        spectra = local['_f3_spectra'](_fh_pd.read_parquet(comp / 'test.parquet'))
        key = identity['metric_key']
        if rerun:
            if not pipeline_done:
                raise ValueError('The native .531 pipeline must finish first')
            previous = policy['read_lists'](root / 'submission_pre_n1c.csv')
            current = policy['read_lists'](target)
            evidence = root / 'frozen_candidate_evidence.parquet'
            model = policy['supports'](_fh_pd.read_parquet(evidence, columns=['molecule_id', 'library_max']))
            end = notebook_start + (8 * 3600 + 55 * 60)
            candidate, details = policy['apply_rows'](current, previous, model, spectra, local, cfg, docs, grade, key, end)
            if details['changes']:
                _fh_write(target, candidate, policy['read_lists'])
            receipt.update(details, status='complete')
        else:
            current = policy['read_lists'](target)
            probe = 'Oc1ccccc1;COc1ccccc1;Oc1ccc(O)cc1'
            usable = [mid for mid in current if spectra.get(mid)][:6]
            if not usable:
                raise ValueError('No visible spectral input for FRNet smoke')
            tested = []
            for mid in usable:
                scores = grade(probe.split(';'), spectra[mid])
                winner, operations = policy['decision'](local, cfg, probe, spectra[mid], docs, grade, key)
                tested.append({'molecule_id': mid, 'finite_scores': sum(v is not None for v in scores),
                               'score_operations': operations, 'decision': winner})
            if not any(item['finite_scores'] > 0 for item in tested):
                raise ValueError('FRNet smoke exercises no finite fragment scores')
            receipt.update(rows=len(current), probes=tested, status='complete')
        receipt.update(weights={name: sha for name, sha in local['_F3_MODELS']}, knowledge_sha256=cfg['knowledge_sha'])
    except Exception as exc:
        receipt.update(status='native_csv_preserved', error=f'{type(exc).__name__}: {exc}')
        if _fh_sha(target) != receipt['input_sha256']:
            raise
    finally:
        _fh_torch.set_num_threads(old_threads)
        receipt.update(output_sha256=_fh_sha(target), elapsed_seconds=round(_fh_time() - started, 3))
        (root / 'exp53_frnet_receipt.json').write_text(_fh_json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
        print('EXP53 FRNET RECEIPT', _fh_json.dumps(receipt), flush=True)


_fh_run(_fh_Path(ROOT), _fh_Path(COMP), bool(IS_RERUN), bool(globals().get('PIPELINE_DONE')), float(NB_T0))
