"""Compare archived pre-fusion lists with final V589 lists under the same fixed external cosine rule."""
from functools import lru_cache
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from rdkit import rdBase

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'experiments/r94_external_promotions')]
from common import RESULTS, WORK, read, save, sha
from metric_key import metric_key

identity = lru_cache(maxsize=None)(metric_key)
AUDIT = WORK / 'submission_source_audit'
R80 = ROOT / '.cache/r80_polarity'


def score(seq, action, conf, truth):
    if action['strict'] and conf < .90:
        chosen = action['smiles']
        seq = [chosen] + [s for s in seq if s != chosen]
    for position, smiles in enumerate(filter(None, seq[:25]), start=1):
        if identity(smiles) == truth:
            return 1. / position
    return 0.


def summarize(group, field):
    before, after = group.full, group[field]
    delta = after - before
    clusters = delta.groupby(group.scaffold).agg(['sum', 'size'])
    draws = np.random.default_rng(94031).integers(len(clusters), size=(5000, len(clusters)))
    sample = clusters['sum'].to_numpy()[draws].sum(axis=1) / clusters['size'].to_numpy()[draws].sum(axis=1)
    return dict(n=len(group), scaffolds=len(clusters),
                full_mrr=before.mean(), candidate_mrr=after.mean(), delta=delta.mean(),
                paired_ci95_by_scaffold=np.quantile(sample, [.025, .975]).tolist(),
                full_top1=int(before.eq(1).sum()), candidate_top1=int(after.eq(1).sum()),
                gained_top1=int((after.eq(1) & before.lt(1)).sum()),
                lost_top1=int((after.lt(1) & before.eq(1)).sum()),
                full_top25=int(before.gt(0).sum()), candidate_top25=int(after.gt(0).sum()),
                gained_top25=int((after.gt(0) & before.eq(0)).sum()),
                lost_top25=int((after.eq(0) & before.gt(0)).sum()))


def compare(roster, actions, lookup, basefile, evidence, expected):
    inputs = lookup / 'e004_candidate_inputs.json'
    assert sha(inputs) == read(lookup / 'e004_verification.json')['hashes'][inputs.name]
    saved = read(inputs)
    prefusion, first = saved['prefusion'], saved['base_tail']
    logged = re.search(r'ICE_UNION: engine candidates added to ICE input:\s*(\d+)',
                       (lookup / 'submission_pipeline.log').read_text(encoding='utf-8'))
    assert logged, 'Missing simulator candidate count in the original notebook output'
    base = pd.read_csv(basefile, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    conf = pd.read_parquet(evidence, columns=['molecule_id', 'library_max']).groupby('molecule_id').library_max.first()
    assert roster.index.is_unique and not conf.isna().any()
    assert set(first) == set(prefusion) == set(roster.index) == set(base.index) == set(actions) == set(conf.index) == set(expected.index)
    rows = []
    for mid, row in roster.iterrows():
        early = score(prefusion[mid], actions[mid], conf[mid], row['key'])
        first_only = score(first[mid][:25], actions[mid], conf[mid], row['key'])
        full = score(base[mid].split(';'), actions[mid], conf[mid], row['key'])
        rank = expected[mid]
        assert full == (1. / rank if rank else 0.), mid
        rows.append(dict(query=mid, source=row.source, scaffold=row.scaffold, prefusion=early,
                         main_before_simulation=first_only, full=full))
    frame = pd.DataFrame(rows)
    empty_after_external = [mid for mid, seq in first.items()
                            if not seq and not (actions[mid]['strict'] and conf[mid] < .90)]
    arms = {field: dict(all=summarize(frame, field),
                        by_source={source: summarize(g, field) for source, g in frame.groupby('source')})
            for field in ('prefusion', 'main_before_simulation')}
    return dict(source_sha256=sha(inputs), full_input_sha256=sha(basefile), **arms,
                engine2_simulator_additions_logged=int(logged.group(1)),
                empty_main_lists_before_external=sum(not seq for seq in first.values()),
                empty_main_lists_after_external=empty_after_external)


def main():
    assert rdBase.rdkitVersion == '2026.03.3'
    for folder, notebook in [(AUDIT, 'casmi26-r94-v589-external-promotion'),
                             (AUDIT / 'r80', 'casmi26-r80-v589-polarity-baseline')]:
        missing = [f for f in ('e004_candidate_inputs.json', 'e004_verification.json', 'submission_pipeline.log')
                   if not (folder / f).exists()]
        if missing:
            from cloud import fetch
            from kaggle.api.kaggle_api_extended import KaggleApi
            folder.mkdir(parents=True, exist_ok=True)
            api = KaggleApi()
            api.authenticate()
            for f in missing:
                fetch(api, 'jarturo/' + notebook, 1, f, folder)
    table = RESULTS / 'comparacion_lider_por_consulta.csv'
    assert sha(table) == read(RESULTS / 'complete_rank_checks.json')['paired']
    roster = pd.read_csv(table).query("stage == 'dual' and mode == 'open'").set_index('query')
    events = WORK / 'dual_policy.json'
    assert sha(events) == read(RESULTS / 'dual_policy_lock.json')['predictions']
    actions = {k: v['open'] for k, v in read(events).items()}
    remote = WORK / 'remote_v1'
    assert sha(remote / 'r94_base.csv') == read(RESULTS / 'core_receipt.json')['base']
    panel = compare(roster, actions, AUDIT, remote / 'r94_base.csv',
                    remote / 'frozen_candidate_evidence.parquet', roster.strict)
    print('R94 checked; comparing the historical lists.', flush=True)

    preds = WORK / 'r80_scaffold_out_predictions.csv'
    assert sha(preds) == read(RESULTS / 'historical_crossfit.json')['predictions']
    history = pd.read_csv(preds).query("bank == 'dual' and mode == 'open'").set_index('query')
    events = WORK / 'history_dual.json'
    assert sha(events) == read(RESULTS / 'history_dual.json')['events']
    actions = {}
    for mid, conditions in read(events).items():
        hit = conditions['open']
        actions[mid] = dict(strict=hit['hit'] and hit['features']['cosine'] >= .90, smiles=hit.get('smiles'))
    truth = pd.read_csv(R80 / 'evaluation_only.csv').set_index('query')
    original = R80 / 'recovery_v1/original'
    assert sha(original / 'submission.csv') == read(ROOT / 'experiments/r80_v589_polarity/recovery_v1.json')['baseline_before_external']
    old = compare(truth, actions, AUDIT / 'r80', original / 'submission.csv',
                  original / 'frozen_candidate_evidence.parquet', history.strict_rank)
    save(HERE / 'comparacion.json', dict(rdkit=rdBase.rdkitVersion, external_cosine=.9,
         internal_protection=.9, R94=panel, R80_historical=old, hidden_score_measured=False,
         interpretation='Retrospective replay of saved lists. Engine 2 also contributed candidates for simulation upstream of the saved pre-fusion lists.'))
    for name, data in [('R94', panel), ('R80', old)]:
        print(name, {k: data[k]['all'] for k in ('prefusion', 'main_before_simulation')}, flush=True)


if __name__ == '__main__':
    main()
