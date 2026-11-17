"""Read-only invariant checks and descriptive error audit; writes only verification."""
import os
os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = os.environ['OPENBLAS_NUM_THREADS'] = '1'
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / 'results'
IDX = ROOT / 'experiments/claude_ciego_clase3_20261106/tools/analog_index'
def load(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))
def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()

manifest, freeze = load('MANIFEST.json'), load('PREDICTIONS_FREEZE.json')
scores, predictions = load('candidate_scores.json'), load('predictions.json')
normalized = load('normalized_many_to_one_scores.json')
norm_pred, norm_freeze = load('normalized_many_to_one_predictions.json'), load('NORMALIZED_AUDIT_FREEZE.json')
assert digest(OUT / 'predictions.json') == freeze['predictions_sha256']
assert digest(OUT / 'candidate_scores.json') == freeze['scores_sha256']
assert digest(OUT / 'MANIFEST.json') == freeze['manifest_sha256']
assert digest(HERE / 'run.py') == manifest['code_sha256']
assert digest(HERE / 'PROTOCOL.txt') == manifest['protocol_sha256']
assert digest(HERE / 'TECHNICAL_AMENDMENT_01.txt') == manifest['technical_amendment_sha256']
assert digest(OUT / 'normalized_many_to_one_predictions.json') == norm_freeze['predictions_sha256']
assert digest(HERE / 'audit_assignment.py') == norm_freeze['code_sha256']
old = json.loads((ROOT / 'experiments/claude_conjugados_aa_20261106/results/products.json').read_text(encoding='utf-8'))
rows_checked = 0
for mid, arms in predictions.items():
    allowed = {k for k, _ in old['products'][mid]}
    for arm, pred in arms.items():
        assert len(pred['slots25']) == 25
        keys = [k for k in pred['slots25'] if k is not None]
        assert keys == pred['ranking'][:25]
        assert len(pred['ranking']) == len(set(pred['ranking']))
        assert set(pred['ranking']) <= allowed
        rows_checked += 1
    for c in scores[mid]:
        assert 0 <= c['one_to_one'] <= 1
        assert c['one_to_one'] <= normalized[mid][c['key']] + 1e-6
        assert 0 <= c['block'] <= 1 and 0 <= c['block_residual'] <= 1
        assert c['key'] in allowed

detail = load('per_query.json')
labels = {x['molecule_id']: x['true_key'] for x in detail}
summary = load('summary.json')
for group, mids in manifest['panel_groups'].items():
    for arm, reported in summary['groups'][group].items():
        if arm not in next(iter(predictions.values())):
            continue
        rr = []
        for mid in mids:
            keys = predictions[mid][arm]['slots25']
            rr.append(1 / (keys.index(labels[mid]) + 1) if labels[mid] in keys else 0)
        assert math.isclose(sum(rr) / len(rr), reported['mrr25'], abs_tol=1e-12)

identities = pd.read_parquet(IDX / 'identities.parquet')
cooh = Chem.MolFromSmarts('[CX3](=O)[OX2H1]')
site_ties = []
for item in detail:
    if 'c3_steroid' not in item['groups'] or item['ranks']['historical_all'] != 1:
        continue
    mid = item['molecule_id']
    chosen = [next(c for c in scores[mid] if c['key'] == key) for key in predictions[mid]['one_to_one']['ranking'][:2]]
    same = (chosen[0]['selected_parent'] == chosen[1]['selected_parent'] and chosen[0]['aa'] == chosen[1]['aa']
            and abs(chosen[0]['one_to_one'] - chosen[1]['one_to_one']) < 1e-12)
    parent = chosen[0]['selected_parent']
    site_ties.append(dict(molecule_id=mid, two_top_candidates_tied_same_parent_AA=same,
                         parent_ident=parent, parent_key=identities.iloc[parent].inchikey14,
                         parent_COOH_sites=len(Chem.MolFromSmiles(identities.iloc[parent].smiles).GetSubstructMatches(cooh)),
                         top_two_keys=[c['key'] for c in chosen], true_key=labels[mid],
                         one_to_one_scores=[c['one_to_one'] for c in chosen],
                         block_scores=[c['block'] for c in chosen],
                         interpretation='Same-block different attachment sites; alphabetical tie-break, not cosine repair, changes historical Top1'))
adducts = np.load(IDX / 'adduct.npy', mmap_mode='r')
chosen_rows = [c['selected_ref_row'] for cc in scores.values() for c in cc if c['selected_ref_row'] is not None]
controls = manifest['panel_groups']['controls']
query_table = pd.read_parquet(ROOT / 'experiments/r10_r8_confirmation_0479_gpu/upload/queries.parquet', columns=['molecule_id', 'adduct'])
result = dict(status='PASS', checked_prediction_rows=rows_checked, candidate_scores_checked=sum(map(len, scores.values())),
              assignment_bound='one-to-one <= normalized many-to-one for every candidate',
              all_scores_and_primary_metrics_verified=True, exact_top_site_ties=site_ties,
              control_queries_with_any_candidate=sum(bool(scores[m]) for m in controls),
              control_queries_with_any_block_signal=sum(any(c['block'] > 0 for c in scores[m]) for m in controls),
              reference_choices_non_H_adduct=sum(int(adducts[r]) not in (0, 6) for r in chosen_rows),
              reference_choices_total=len(chosen_rows),
              selected_query_adducts=query_table.loc[query_table.molecule_id.isin(scores), 'adduct'].value_counts().to_dict(),
              index_input_hashes={n: digest(IDX / (n + '.npy')) for n in ('prec', 'mode', 'ident', 'mz', 'w', 'adduct')},
              index_manifest_sha256=digest(IDX / 'manifest.json'),
              limitations=['Retrospective observed development; no B* inference or leaderboard metric',
                           'Historical candidate selection used original many-to-one score',
                           'Parent lineage reconstructed because original parent_id missing',
                           'Reference-count prior counts compatible query/reference pairs, not unique acquisitions',
                           'AA ion hypotheses condition on polarity only; reference adduct may differ',
                           'This is a block judge, not a validated attachment-site localizer'])
(OUT / 'VERIFICATION.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in result.items() if k != 'index_input_hashes'}, ensure_ascii=False), flush=True)
