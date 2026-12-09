"""Evaluate the sealed MFSA sodium candidate lists and local Full1 policy."""

from statistics import mean

from census import EXP29, HERE, digest, read, write
from score_losses import RECEIPT, RESULT, patched


def span(candidates, truth, field, position=None, positive=False):
    if truth not in candidates:
        return None
    key = lambda row: row[field] if position is None else row[field][position]
    truth_score = key(candidates[truth])
    if positive and truth_score <= 0:
        return None
    higher = sum(key(row) > truth_score for row in candidates.values())
    tied = sum(key(row) == truth_score for row in candidates.values())
    return [1 + higher, higher + tied]


def rank(keys, truth):
    return keys.index(truth) + 1 if truth in keys else None


def rr(position):
    return 1 / position if position is not None else 0.


def effects(rows, field='after'):
    if not rows:
        return dict(n=0, hits_before=0, hits_after=0, gained=[], lost=[], mrr_before=None,
                    mrr_after=None, delta_mrr=None)
    gained = [mid for mid, row in rows.items() if row['before'] is None and row[field] is not None]
    lost = [mid for mid, row in rows.items() if row['before'] is not None and row[field] is None]
    return dict(n=len(rows), hits_before=sum(row['before'] is not None for row in rows.values()),
                hits_after=sum(row[field] is not None for row in rows.values()), gained=gained, lost=lost,
                mrr_before=mean(rr(row['before']) for row in rows.values()),
                mrr_after=mean(rr(row[field]) for row in rows.values()),
                delta_mrr=mean(rr(row[field])-rr(row['before']) for row in rows.values()))


def mean_field(records, key):
    return mean(row[key] for row in records)


def main():
    frozen = read(RECEIPT)
    if digest(RESULT) != frozen['scores_sha256']:
        raise ValueError('Blind scores changed')
    truth_path = EXP29/'labels.json'
    if digest(truth_path) != read(EXP29/'cohort_manifest.json')['labels_sha256']:
        raise ValueError('MFSA labels changed')
    scores = read(RESULT)
    labels = {row['molecule_id']: row['truth_metric_key'] for row in read(truth_path)}
    if set(labels) != set(scores['full1']):
        raise ValueError('MFSA labels and blind scores differ')
    rows = {}
    references = scores['eligible']
    for mid, truth in labels.items():
        base = scores['full1'][mid]
        case = references.get(mid)
        before = rank(base, truth)
        if case is None:
            rows[mid] = dict(eligible=False, before=before, after=before)
            continue
        candidates = case['candidates']
        winner = case['sodium']
        donor_id = case['nearest_donor']
        donors = case['donor_winners'] or [{'key': None}] * (len(scores['donor_order']) - 1)
        rows[mid] = dict(
            eligible=True, before=before, after=rank(case['full1_after'], truth),
            candidates=len(candidates), paths=case['paths'], failed_paths=case['failed_paths'],
            theory=truth in candidates, sodium_mass=bool(candidates.get(truth) and candidates[truth][3]),
            support_rank=span(candidates, truth, 1), prior_h_rank=span(candidates, truth, 2),
            prior_h_positive=span(candidates, truth, 2, positive=True), sodium_rank=span(candidates, truth, 4),
            sodium_positive=span(candidates, truth, 4, positive=True),
            sodium_candidate_count=sum(row[4] > 0 for row in candidates.values()),
            fired=winner['key'] is not None, correct=winner['key'] == truth,
            top_ties=winner['ties'], winning_score=winner['score'],
            donor_truth_ranks=[span(candidates, truth, 5, j, positive=True) for j in range(len(donors))],
            donor_correct=[win['key'] == truth for win in donors],
            donor_fired=[win['key'] is not None for win in donors],
            donor_after=[rank(patched(base, win), truth) for win in donors],
            nearest_donor=donor_id, nearest_got=rank(patched(base, donors[donor_id]), truth) if donor_id is not None and donors else before,
        )
    eligible = {mid: row for mid, row in rows.items() if row['eligible']}
    n_control = len(scores['donor_order']) - 1
    controls = []
    for j in range(n_control):
        controls.append(dict(correct=sum(row['donor_correct'][j] for row in eligible.values()),
                             fired=sum(row['donor_fired'][j] for row in eligible.values()),
                             supported=sum(row['donor_truth_ranks'][j] is not None for row in eligible.values()),
                             **effects({mid: dict(before=row['before'], after=row['donor_after'][j])
                                        for mid, row in eligible.items()})))
    supported = sum(row['sodium_positive'] is not None for row in eligible.values())
    total = dict(queries=len(rows), sodium=len(scores['donor_order']), eligible=len(eligible),
                 truncated=scores['truncated'], candidates=sum(row['candidates'] for row in eligible.values()),
                 theory_reachable=sum(row['theory'] for row in eligible.values()),
                 true_sodium_mass=sum(row['sodium_mass'] for row in eligible.values()),
                 true_prior_h=sum(row['prior_h_positive'] is not None for row in eligible.values()),
                 true_sodium_supported=supported,
                 fired=sum(row['fired'] for row in eligible.values()), correct=sum(row['correct'] for row in eligible.values()),
                 full1_all=effects(rows), full1_eligible=effects(eligible),
                 nearest=effects({mid: row for mid, row in eligible.items() if row['nearest_donor'] is not None}, 'nearest_got'),
                 donor=dict(n=n_control, mean_fired=mean_field(controls, 'fired'),
                            mean_matches=mean_field(controls, 'correct'), mean_supported=mean_field(controls, 'supported'),
                            mean_delta_mrr=mean_field(controls, 'delta_mrr'), max_supported=max(row['supported'] for row in controls),
                            exact_rotation_tail=(1 + sum(row['supported'] >= supported for row in controls)) / (n_control + 1)))
    write(HERE/'losses_results.json', dict(total=total, rows=rows, controls=controls, labels_sha256=digest(truth_path),
                                          blind_sha256=digest(RESULT)))
    print(total, flush=True)


if __name__ == '__main__':
    main()
