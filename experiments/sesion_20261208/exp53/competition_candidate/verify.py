"""Check packaged decisions and a visible-format smoke without touching Kaggle."""

import csv
import shutil
from tempfile import TemporaryDirectory
from time import time

import numpy as np
import pandas as pd
import torch

from build import SOURCE, package, read
from native import HERE, ROOT, RUN, reference, sha
from policy import promoted, read_lists, scorer, split


def write_lists(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['molecule_id', 'smiles'])
        writer.writerows(rows.items())


def verify():
    package()
    torch.set_num_threads(4)
    metadata = read(HERE / 'kernel/kernel-metadata.json')
    base_meta = read(SOURCE / 'kernel-metadata.json')
    notebook_source = read(SOURCE / base_meta['code_file'])
    candidate = read(HERE / 'kernel' / metadata['code_file'])
    assert candidate['cells'][:-1] == notebook_source['cells'] and len(candidate['cells']) == 42
    for key in ('dataset_sources', 'competition_sources', 'kernel_sources', 'docker_image', 'machine_shape'):
        assert metadata[key] == base_meta[key]
    assert metadata['is_private'] and not metadata['enable_internet'] and metadata['docker_image_pinning_type'] == 'original'
    cell = candidate['cells'][-1]['source']
    assert not any(item in cell for item in ('BT_', '/replay_ranked.csv', 'labels.json', 'exp19', 'MIST', 'CIeaD'))
    until = cell.rindex('\n_fh_run(')
    packaged = {}
    exec(compile(cell[:until], 'packaged-exp53-definitions', 'exec'), packaged)
    local = {'np': np, 'pd': pd}
    exec(compile(packaged['_FH_SCORING_SOURCE'], 'packaged-exp53-frnet', 'exec'), local)
    oracle, oracle_ff, oracle_models, cfg = reference.notebook_functions()
    assert cfg == packaged['_FH_CONFIG']
    checks, max_diff = {}, 0.
    with TemporaryDirectory(prefix='exp53-local-parity-', dir=HERE) as temp:
        from pathlib import Path
        workspace = Path(temp)
        dataset = workspace / 'inputs'
        dataset.mkdir()
        shutil.copyfile(reference.DOCS, dataset / 'natural_products.parquet')
        for file in ('fragfeat.py', 'model.py', 'fr_model.pt'):
            shutil.copyfile(HERE.parent / 'assets' / file, dataset / file)
        model_ff, models, _ = local['_f3_load'](dataset)
        emit = scorer(local, model_ff, models)
        expected_logits = scorer(oracle, oracle_ff, oracle_models)
        for panel, (folder, base_dir) in reference.PANELS.items():
            official = read_lists(ROOT / base_dir / 'replay_ranked.csv')
            snapshot = read_lists(ROOT / base_dir / 'submission_pre_n1c.csv')
            preds = read(RUN / f'{panel}_blind.json')
            available = [mid for mid, item in preds.items() if not item['protected']]
            changed = [mid for mid in available if preds[mid]['actual']]
            guard = [mid for mid, item in preds.items() if item['protected']]
            scan_frame = pd.read_parquet(ROOT / folder / 'blind/casmi_blind_panel.parquet')
            multi = [mid for mid, events in scan_frame.groupby('molecule_id') if events.adduct.nunique() > 1 and mid in available]
            selected = list(dict.fromkeys(changed[:2] + multi[:2] + available[:2] + guard[:2]))
            assert selected
            source = workspace / panel
            source.mkdir()
            fragment = scan_frame[scan_frame.molecule_id.isin(selected)]
            fragment.to_parquet(source / 'test.parquet', index=False)
            evidence = pd.read_parquet(ROOT / base_dir / 'frozen_candidate_evidence.parquet')
            evidence[evidence.molecule_id.isin(selected)].to_parquet(source / 'frozen_candidate_evidence.parquet', index=False)
            write_lists(source / 'submission.csv', {mid: official[mid] for mid in selected})
            write_lists(source / 'submission_pre_n1c.csv', {mid: snapshot[mid] for mid in selected})
            views = local['_f3_spectra'](fragment)
            for mid in selected:
                ss = split(official[mid])[:9]
                points = views.get(mid, [])
                matched = [points] + [[r for r in points if r['adduct'] == a] for a in set(r['adduct'] for r in points)]
                for group in matched:
                    if not group or not ss:
                        continue
                    computed = np.array([v if v is not None else np.nan for v in emit(ss, group)])
                    expected = np.array([v if v is not None else np.nan for v in expected_logits(ss, group)])
                    np.testing.assert_allclose(computed, expected, atol=1e-6, rtol=1e-6, equal_nan=True)
                    if np.isfinite(expected).any():
                        max_diff = max(max_diff, float(np.nanmax(abs(computed - expected))))
            packaged['_fh_run'](source, source, True, True, time(), dataset)
            receipt = read(source / 'exp53_frnet_receipt.json')
            assert receipt['status'] == 'complete' and receipt['fragment_scored'] > 0
            expected = {mid: promoted(official[mid], preds[mid]['actual'], reference.official) for mid in selected}
            assert read_lists(source / 'submission.csv') == expected
            checks[panel] = receipt
        repo = ROOT.parent.parent / 'Codex/Proyectos/casmi26-molecule-id/data'
        if not (repo / 'test.parquet').exists():
            repo = Path('C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/data')
        smoke = workspace / 'placeholder'
        smoke.mkdir()
        shutil.copyfile(repo / 'sample_submission.csv', smoke / 'submission.csv')
        old = sha(smoke / 'submission.csv')
        packaged['_fh_run'](smoke, repo, False, False, time(), dataset)
        receipt = read(smoke / 'exp53_frnet_receipt.json')
        assert receipt['status'] == 'complete' and old == sha(smoke / 'submission.csv')
        checks['visible'] = receipt
    (HERE / 'verification.json').write_text(__import__('json').dumps({'package_sha256': sha(HERE/'kernel'/metadata['code_file']),
          'prior_cells_preserved': 41, 'maximum_fragment_difference': max_diff, 'checks': checks}, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    verify()
