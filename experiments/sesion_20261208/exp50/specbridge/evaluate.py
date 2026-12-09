"""Compare sealed SpecBridge proposals to the recovered .531 and Exp19 rankings."""

from collections import Counter
from statistics import mean

from pilot import HERE, PANELS, PLAN, RECORD, ROOT, SCORES, canonical, digest, read, write


MGF = HERE/'weights/SpecBridge_MassSpecGym_dataset.mgf'


def train_inventory():
    if digest(MGF, 'md5') != 'e93571f844c1621cca49b14055269594':
        raise ValueError('Frozen MSGYM evaluation dataset differs from publication')
    folds = Counter()
    adducts = Counter()
    by_smiles = {}
    fields = {'SMILES', 'INCHIKEY', 'PARENT_MASS', 'FOLD', 'ADDUCT'}
    with MGF.open(encoding='utf8') as source:
        for line in source:
            if line.startswith('BEGIN IONS'):
                record = {}
            elif line.startswith('END IONS'):
                fold = record.get('FOLD', '').lower()
                folds[fold] += 1
                adducts[f"{fold}:{record.get('ADDUCT', '')}"] += 1
                if fold == 'train' and record.get('SMILES'):
                    by_smiles[record['SMILES']] = (record.get('INCHIKEY'), float(record['PARENT_MASS']))
            elif '=' in line:
                key, value = line.strip().split('=', 1)
                if key in fields:
                    record[key] = value
    return by_smiles, dict(folds=folds, adducts=adducts, unique_train_smiles=len(by_smiles), hash=digest(MGF))


def exposure(standards, train):
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    targets = {}
    for mid, row in standards.items():
        mol = Chem.MolFromSmiles(row['smiles'])
        if mol is None:
            raise ValueError(f'Cannot parse sealed truth for {mid}')
        targets[mid] = Descriptors.ExactMolWt(mol), row['truth_metric_key']
    matches = set()
    for s, (key, mass) in train.items():
        for mid, (target_mass, truth) in targets.items():
            if key == truth or (abs(mass - target_mass) <= .02 and canonical(s) == truth):
                matches.add(mid)
    return matches


def rank(seq, truth):
    try:
        return seq.index(truth) + 1
    except ValueError:
        return None


def promote(base, key):
    return ([key] + [row for row in base if row != key])[:25] if key else base


def one(ranked):
    if not ranked:
        return None
    first, score = ranked[0]
    return first if score > 0 and (len(ranked) == 1 or ranked[1][1] < score - 1e-7) else None


def position_span(ranked, true):
    score = next((s for key, s in ranked if key == true), None)
    if score is None:
        return None
    return [1 + sum(s > score + 1e-7 for _, s in ranked), sum(s >= score - 1e-7 for _, s in ranked)]


def measure(before, after):
    if not before:
        return dict(n=0)
    rr = lambda rank: 1 / rank if rank is not None and rank <= 25 else 0.
    deltas = [rr(b)-rr(a) for a,b in zip(before, after, strict=True)]
    return dict(n=len(before), top1=sum(r == 1 for r in after), top25=sum(rr(r) > 0 for r in after),
                mrr=mean(rr(r) for r in after), delta_mrr=mean(deltas),
                gained=sum(rr(a) == 0 < rr(b) for a,b in zip(before, after, strict=True)),
                lost=sum(rr(b) == 0 < rr(a) for a,b in zip(before, after, strict=True)),
                gained_top1=sum(a != 1 and b == 1 for a,b in zip(before, after, strict=True)),
                lost_top1=sum(a == 1 and b != 1 for a,b in zip(before, after, strict=True)))


def panel_results(panel, data, scored, train, labels):
    exposed = exposure(labels, train)
    rows = {}
    for mid, label in labels.items():
        key = label['truth_metric_key']
        base = data['base'][mid]
        fresh = promote(base, data['exp19'].get(mid))
        cases = scored['actual'].get(mid, [])
        record = dict(actual_rank=position_span(cases, key), base=rank(base, key), exp19=rank(fresh, key),
                      supported=mid in scored['actual'], candidates=len(cases),
                      covered=key in data['pools'][mid], train_overlap=mid in exposed)
        for arm in ('actual', 'donor'):
            ranking = scored[arm].get(mid, [])
            head = one(ranking)
            agree = head if head and head == data['isdb'].get(mid) else None
            record[arm] = dict(head=head, agrees=bool(agree), correct=head == key, correct_agree=agree == key,
                               from_base=rank(promote(base, head), key), from_exp19=rank(promote(fresh, head), key),
                               agreed_base=rank(promote(base, agree), key), agreed_exp19=rank(promote(fresh, agree), key),
                               direct=position_span(ranking, key))
        rows[mid] = record

    cohorts = dict(all=list(rows), protonated=[mid for mid,r in rows.items() if r['supported']],
                   donor_within_20_da=[mid for mid, pair in data['donor'].items() if pair[1] <= 20],
                   adapter_train_excluded=[mid for mid,r in rows.items() if not r['train_overlap']])
    if panel == 'rypar':
        qc = read(PANELS[panel][0]/'label_qc.json')
        exclusions = {r['molecule_id'] for r in qc['exclude_from_sensitivity']}
        cohorts['label_qc'] = sorted(set(rows) - exclusions)
    reports = {}
    for cohort, mids in cohorts.items():
        group = [rows[mid] for mid in mids]
        base = [r['base'] for r in group]
        fresh = [r['exp19'] for r in group]
        result = dict(n=len(group), protonated=sum(r['supported'] for r in group),
                      pool_ceiling=sum(r['covered'] and r['supported'] for r in group),
                      train_overlap=sum(r['train_overlap'] for r in group),
                      baseline=measure(base, base), exp19=measure(base, fresh))
        for arm in ('actual', 'donor'):
            rr = [r[arm] for r in group]
            result[arm] = dict(direct=measure([None]*len(rr), [r['direct'][1] if r['direct'] else None for r in rr]),
                               fired=sum(bool(r['head']) for r in rr), exact=sum(r['correct'] for r in rr),
                               agreed=sum(r['agrees'] for r in rr), exact_agreed=sum(r['correct_agree'] for r in rr),
                               from_base=measure(base, [r['from_base'] for r in rr]),
                               from_exp19=measure(fresh, [r['from_exp19'] for r in rr]),
                               agreed_base=measure(base, [r['agreed_base'] for r in rr]),
                               agreed_exp19=measure(fresh, [r['agreed_exp19'] for r in rr]))
        reports[cohort] = result
    return dict(rows=rows, cohorts=reports)


def main():
    sealed = read(RECORD)
    if digest(SCORES) != sealed['score_sha256'] or digest(PLAN) != sealed['input_sha256']:
        raise ValueError('SpecBridge scores or inputs changed after sealing')
    train, protocol = train_inventory()
    frozen = read(PLAN)['panels']
    ranked = read(SCORES)
    result = {}
    label_hashes = {}
    for panel, (panel_root, _) in PANELS.items():
        path = panel_root/'labels.json'
        labels = {row['molecule_id']: row for row in read(path)}
        label_hashes[panel] = digest(path)
        if set(labels) != set(frozen[panel]['pools']):
            raise ValueError(f'Labels changed for {panel}')
        result[panel] = panel_results(panel, frozen[panel], ranked[panel], train, labels)
        print(panel, result[panel]['cohorts']['all'], flush=True)
    write(HERE/'results.json', dict(panels=result, training=protocol, labels_sha256=label_hashes,
                                   scores_sha256=digest(SCORES), eval_sha256=digest(HERE/'evaluate.py')))


if __name__ == '__main__':
    main()
