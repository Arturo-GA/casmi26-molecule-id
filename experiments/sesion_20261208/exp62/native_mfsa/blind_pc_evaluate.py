"""Evaluate all MFSA catalogue controls only after the blind heads are sealed."""

from statistics import mean

from blind_pc_fetch import OUT, PROTOCOL, ROOT, read, save, sha


def rank(entries, key):
    return entries.index(key) + 1 if key in entries else None


def recip(value):
    return 1.0 / value if value else 0.0


def result(rows, arm):
    return {
        'changed': sum(bool(row[arm]['insertions']) for row in rows),
        'rescued': sum(bool(row[arm]['rank']) and not row['base'] for row in rows),
        'lost': sum(not row[arm]['rank'] and bool(row['base']) for row in rows),
        'rescued_names': [r['name'] for r in rows if not r['base'] and r[arm]['rank']],
        'lost_names': [r['name'] for r in rows if r['base'] and not r[arm]['rank']],
        'loss_details': [{'name': r['name'], 'base_rank': r['base']} for r in rows
                         if r['base'] and not r[arm]['rank']],
        'delta_mrr': mean(recip(r[arm]['rank']) - recip(r['base']) for r in rows),
    }


def summarize(rows, arms):
    return {'n': len(rows), 'available': sum(r['available'] for r in rows),
            'formula_agreement': sum(r['formula_agreement'] for r in rows),
            'baseline_omissions': sum(not r['base'] for r in rows),
            'base_top1': sum(r['base'] == 1 for r in rows), 'base_top25': sum(bool(r['base']) for r in rows),
            'base_mrr': mean(recip(r['base']) for r in rows),
            'full_catalogue_truth': sum(bool(r['full_catalogue_rank']) for r in rows),
            'arms': {arm: result(rows, arm) for arm in arms}}


def run():
    heads = OUT / 'blind_decisions.json'
    tails = OUT / 'blind_tail.json'
    freeze_path = OUT / 'predictions_freeze.json'
    tail_path = OUT / 'tail_freeze.json'
    freeze = read(freeze_path)
    tail_seal = read(tail_path)
    assert sha(PROTOCOL) == freeze['protocol_sha256']
    assert sha(heads) == freeze['decisions_sha256'] and sha(tails) == tail_seal['decisions_sha256']
    assert sha(freeze_path) == tail_seal['parent_sha256']
    for mid, expected in freeze['ranking_sha256'].items():
        assert sha(OUT / f'full1_{mid}.json') == expected
    blind, tail = read(heads), read(tails)
    assert len(blind) == len(tail) == 40 and set(blind) == set(tail)
    labels_path = ROOT / 'exp29/labels.json'
    assert sha(labels_path) == read(ROOT / 'exp29/cohort_manifest.json')['labels_sha256']
    labels = {row['molecule_id']: row for row in read(labels_path)}
    assert set(blind) == set(labels)
    exp61 = read(ROOT / 'exp61/extended_results.json')
    exp62 = read(ROOT / 'exp62/results.json')
    cohort_members = {}
    for phase, run, artifact in (('pilot', 'exp61', 'extended_freeze.json'),
                                 ('confirmation', 'exp62', 'prediction_freeze.json')):
        folder = ROOT / run
        cohort = folder / 'cohort.json'
        assert sha(cohort) == read(folder / artifact)['cohort']
        for mid in read(cohort)['mfsa']:
            assert mid not in cohort_members
            cohort_members[mid] = phase
    rescued_before = {(row['mid'], 'exp61_consensus') for row in exp61['rows']
                      if row['panel'] == 'mfsa' and not row['base'] and row['consensus']}
    rescued_before.update((row['mid'], f'exp62_{method}') for row in exp62['rows']
                          for method in ('atlas', 'consensus')
                          if row['panel'] == 'mfsa' and not row['base'] and row[method])
    arms = tuple(channel + '_' + name for channel in ('real', 'donor') for name in
                 ('consensus', 'consensus_formula_guard', 'atlas_alone', 'atlas_tail', 'atlas_tail_formula_guard'))
    outcomes = {}
    examples = {}
    for mid, by_config in blind.items():
        label = labels[mid]
        truth = label['truth_metric_key']
        source_ranks = read(OUT / f'full1_{mid}.json')
        for config, record in by_config.items():
            base = record['base']
            item = {'mid': mid, 'name': label['name'], 'base': rank(base, truth), 'available': record['atlas_available'],
                    'cohort': cohort_members.get(mid, 'outside'),
                    'formula_agreement': record['supports_frozen_formula'],
                    'full_catalogue_rank': rank([row[0] for row in source_ranks[config]['ordered']], truth)}
            for arm in arms:
                channel, name = arm.split('_', 1)
                method = record['insertion'].get(channel, {})
                choice = method.get(name)
                picks = tail[mid][config].get(channel, {}).get(name, [])
                if choice:
                    picks = [choice]
                assert not set(base) & set(picks) and len(picks) <= 3
                after = base[:25-len(picks)] + picks
                item[arm] = {'rank': rank(after, truth), 'insertions': picks}
            outcomes.setdefault(config, []).append(item)
            if any(picked == mid for picked, _ in rescued_before) or label['name'].lower() in {
                    'daphnepedunin c', 'daphnepedunin d', 'daphnepedunin f', 'daphnepedunin h'}:
                examples.setdefault(label['name'], {})[config] = {
                    'base': item['base'], 'rank_in_full_catalogue': item['full_catalogue_rank'],
                    'atlas_eligible': item['available'], 'formula_agreement': item['formula_agreement'],
                    'real_consensus': item['real_consensus']['rank'], 'real_atlas_tail': item['real_atlas_tail']['rank'],
                    'donor_consensus': item['donor_consensus']['rank'], 'donor_atlas_tail': item['donor_atlas_tail']['rank'],
                    'original_rescue': sorted(arm for picked, arm in rescued_before if picked == mid),
                }
    summary = {}
    for config, rows in outcomes.items():
        summary[config] = summarize(rows, arms)
        summary[config]['cohorts'] = {
            phase: summarize([row for row in rows if row['cohort'] == phase], arms)
            for phase in ('pilot', 'confirmation', 'outside')
        }
    save(OUT / 'evaluation.json', {'freeze_sha256': sha(freeze_path), 'tail_freeze_sha256': sha(tail_path),
                                  'scope': 'post-hoc catalogue-availability sensitivity on a different ranker from .531',
                                  'summary': summary, 'named_cases': examples, 'rows': outcomes})
    print(summary, flush=True)
    print(examples, flush=True)


if __name__ == '__main__':
    run()
