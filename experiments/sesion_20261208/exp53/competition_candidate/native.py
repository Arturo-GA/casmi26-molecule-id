"""Re-evaluate the frozen FRNet head and donor on genuine .531 input lists."""

import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = HERE / 'native'
sys.path.insert(0, str(HERE.parent))
import replicate as reference
from policy import decision, promoted, protection, read_lists, scorer, split, supports

import pandas as pd
import torch


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def dump(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + '\n', encoding='utf-8')


def freeze():
    start = perf_counter()
    RUN.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    scope, ff, nets, cfg = reference.notebook_functions()
    docs = scope['knowledge'](pd.read_parquet(reference.DOCS, columns=['scorer_key', 'kingdoms', 'n_organisms', 'n_references']))
    score = scorer(scope, ff, nets)
    prior = read(HERE.parent / 'freeze.json')
    assert sha(reference.NOTEBOOK) == prior['notebook'] and sha(Path(reference.__file__)) == prior['code']
    cert = {}
    for panel, (root, path) in reference.PANELS.items():
        panel_path, source = ROOT / root, ROOT / path
        views_path = panel_path / 'blind/casmi_blind_panel.parquet'
        source_path = source / 'replay_ranked.csv'
        earlier_path = source / 'submission_pre_n1c.csv'
        evidence = source / 'frozen_candidate_evidence.parquet'
        old_path = HERE.parent / f'{panel}_blind.json'
        frozen_donors = ROOT / 'exp43' / f'{panel}_donors.json'
        exp19_path = ROOT / 'exp19/competition_candidate/parity' / f'{panel}_head_tail.csv'
        receipt = read(source / 'replay_audit.json')
        assert sha(views_path) == receipt['query_sha'] == prior['sources'][panel]['input']
        assert sha(source_path) == receipt['final_sha'] and sha(old_path) == prior['sources'][panel]['output']
        assert sha(exp19_path) == read(ROOT / 'exp23' / f'{panel}_official.json')['policies']['ice_tail']['lists_sha256']
        old = read(old_path)
        base = read_lists(source_path)
        exp19 = read_lists(exp19_path)
        assert set(base) == set(exp19) == set(old)
        earlier = read_lists(earlier_path)
        assert set(base) == set(earlier)
        library = supports(pd.read_parquet(evidence, columns=['molecule_id', 'library_max']))
        spectra = scope['_f3_spectra'](pd.read_parquet(views_path))
        donor = {m: v['donor'] for m, v in read(frozen_donors).items()}
        rows, counts = {}, {'protected': 0, 'reused': 0, 'recalculated': 0, 'raw_scores': 0, 'reuse_rechecks': 0}
        frozen_score_windows = {}
        for mid, smiles in base.items():
            guard = protection(mid, smiles, earlier, library, reference.official)
            assert guard == old[mid]['protected']
            counts['protected'] += int(guard)
            reuse = split(smiles)[:9] == split(exp19[mid])[:9]
            current = {'protected': guard, 'actual': None, 'donor': None}
            if not guard:
                for arm, sid in [('actual', mid), ('donor', donor.get(mid))]:
                    if reuse:
                        current[arm] = old[mid][arm]
                        counts['reused'] += 1
                    if not reuse or counts['reuse_rechecks'] < 2:
                        trace = []

                        def watched(items, group):
                            values = score(items, group)
                            trace.append({'adducts': [v['adduct'] for v in group], 'values': values})
                            return values

                        candidate, calls = decision(scope, cfg, smiles, spectra.get(sid, []), docs, watched, reference.official)
                        counts['raw_scores'] += calls
                        frozen_score_windows.setdefault(mid, {})[arm] = trace
                        if reuse:
                            assert candidate == current[arm], (panel, mid, arm, candidate, current[arm])
                            counts['reuse_rechecks'] += 1
                        else:
                            counts['recalculated'] += 1
                            current[arm] = candidate
            rows[mid] = current
        predictions = RUN / f'{panel}_blind.json'
        traces = RUN / f'{panel}_traces.json'
        dump(predictions, rows)
        dump(traces, frozen_score_windows)
        cert[panel] = {'counts': counts, 'predictions': sha(predictions), 'traces': sha(traces),
                       'inputs': {p.relative_to(ROOT).as_posix(): sha(p) for p in (source_path, earlier_path, evidence, views_path,
                                                                                old_path, frozen_donors, exp19_path)}}
        print(panel, counts, 'changes', sum(bool(r['actual']) for r in rows.values()), flush=True)
    dump(RUN / 'prediction_freeze.json', {'panels': cert, 'assets_notebook': sha(reference.NOTEBOOK),
         'code': {p.name: sha(p) for p in (HERE / 'native.py', HERE / 'policy.py', HERE / 'PROTOCOL.md')},
         'seconds': perf_counter() - start})


def evaluate():
    result, pairs = {}, []
    stamp = read(RUN / 'prediction_freeze.json')
    assert all(sha(HERE / name) == expected for name, expected in stamp['code'].items())
    for panel, (root, replay) in reference.PANELS.items():
        pre = stamp['panels'][panel]
        assert all(sha(ROOT / p) == value for p, value in pre['inputs'].items())
        predictions = RUN / f'{panel}_blind.json'
        assert sha(predictions) == pre['predictions']
        base = read_lists(ROOT / replay / 'replay_ranked.csv')
        rows = read(predictions)
        labels_path = ROOT / root / 'labels.json'
        gold = {r['molecule_id']: r['truth_metric_key'] for r in read(labels_path)}
        assert set(rows) == set(base) == set(gold)
        result[panel] = {'labels': sha(labels_path), 'counts': pre['counts']}
        for arm in ('actual', 'donor'):
            own = []
            for mid, rec in rows.items():
                old = base[mid]
                new = promoted(old, rec[arm], reference.official)
                before = reference.rank([reference.official(s) for s in split(old)], gold[mid])
                after = reference.rank([reference.official(s) for s in split(new)], gold[mid])
                own.append({'panel': panel, 'arm': arm, 'molecule_id': mid, 'original_rank': before,
                            'final_rank': after, 'insertions': int(old != new), 'protected': rec['protected'], 'winner': rec[arm]})
            result[panel][arm] = reference.summarize(pd.DataFrame(own))
            pairs.extend(own)
        print(panel, 'delta', result[panel]['actual']['delta_mrr'], 'control', result[panel]['donor']['delta_mrr'], flush=True)
    with (RUN / 'paired.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    total = reference.summarize(pd.DataFrame(pairs).query("arm == 'actual'"))
    dump(RUN / 'results.json', {'panels': result, 'pooled_actual': total, 'freeze': sha(RUN / 'prediction_freeze.json')})
    print('pooled', total, flush=True)


if __name__ == '__main__':
    freeze()
    evaluate()
