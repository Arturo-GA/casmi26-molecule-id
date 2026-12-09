"""Measure an observable necessary condition for a formula-conditioned generator."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors


ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'exp11'
PANELS = {'rypar': ROOT/'exp03/panel', 'ciead': ROOT/'exp03/panel/ciead', 'myco': ROOT/'exp07/myco_panel'}
BASE = {'rypar': ROOT/'exp03/base531/results', 'ciead': ROOT/'exp03/base531/ciead/results',
        'myco': ROOT/'exp07/base531/results'}
PROTON = 1.007276466621


@lru_cache(maxsize=None)
def formula(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) or len(Chem.GetMolFrags(mol)) != 1:
        return '', 0.
    return rdMolDescriptors.CalcMolFormula(mol), Descriptors.ExactMolWt(mol)


def from_simulator(path):
    ranks = pd.read_parquet(path)
    positives = ranks[ranks.score.gt(0)]
    leaders = positives[positives.score.eq(positives.groupby('molecule_id').score.transform('max'))]
    groups = {}
    for mid, group in leaders.groupby('molecule_id'):
        forms = {formula(s) for s in group.smiles}
        if len({f for f, _ in forms}) == 1:
            groups[mid] = next(iter(forms))
    return groups, ranks.groupby('molecule_id').metric_key.agg(set).to_dict()


def from_base(path):
    import sys
    sys.path.insert(0, str(ROOT/'exp03'))
    from evaluate_rescues import key
    results = {}
    for mid, smiles in pd.read_csv(path, dtype=str, keep_default_na=False).itertuples(index=False):
        structures = {}
        for s in smiles.split(';'):
            k = key(s.strip())
            if k:
                structures.setdefault(k, s.strip())
        front = [formula(s) for s in list(structures.values())[:5]]
        votes = Counter(f for f, _ in front if f)
        f = next((v for v, n in votes.items() if n > len(front)/2), '')
        results[mid] = (next((pair for pair in front if pair[0] == f and f), ('', 0.)), list(structures))
    return results


def compatible(pair, measured):
    f, mass = pair
    return f if f and any(abs(mass-m) <= m*1.e-5 for m in measured) else ''


def run(panel, paired):
    source = PANELS[panel]
    blind = source/'blind/casmi_blind_panel.parquet'
    h = sha256(blind.read_bytes()).hexdigest()
    if h != json.loads((source/'blind/blind_manifest.json').read_bytes())['sha256']:
        raise ValueError('Changed blind panel')
    qs = pd.read_parquet(blind, columns=['molecule_id','adduct','precursor_mz'])
    sim = ROOT/'exp01/results/novel'
    a, possible_a = from_simulator(sim/f'{panel}_lotus_ranked.parquet')
    b, possible_b = from_simulator(sim/f'{panel}_ice_ranked.parquet')
    if paired:
        csv = BASE[panel]/'replay_ranked.csv'
        audit = json.loads((BASE[panel]/'replay_audit.json').read_bytes())
        if h != audit['query_sha'] or sha256(csv.read_bytes()).hexdigest() != audit['final_sha']:
            raise ValueError('Changed baseline or blind panel')
        baseline = from_base(csv)
        if set(baseline) != set(qs.molecule_id):
            raise ValueError('Missing base query')
    records = []
    for mid, group in qs.groupby('molecule_id'):
        mass = (group[group.adduct.eq('[M+H]+')].precursor_mz - PROTON).dropna()
        observed = float(mass.median()) if len(mass) else np.nan
        left = compatible(a.get(mid, ('', 0.)), mass)
        right = compatible(b.get(mid, ('', 0.)), mass)
        entry = dict(molecule_id=mid, protonated=bool(len(mass)), median_mass=observed,
                     sim_consensus=left if left == right else '')
        if paired:
            entry['base_majority'] = compatible(baseline[mid][0], mass)
        records.append(entry)
    pred = pd.DataFrame(records).set_index('molecule_id')
    validated = HERE/'results'
    validated.mkdir(parents=True, exist_ok=True)
    suffix = 'paired' if paired else 'sim'
    frozen = validated/f'{panel}_{suffix}_predictions.csv'
    raw = pred.to_csv(lineterminator='\n').encode()
    if frozen.exists() and frozen.read_bytes() != raw:
        raise ValueError('Earlier formula predictions changed')
    if not frozen.exists():
        frozen.write_bytes(raw)
    labels = pd.read_json(source/'labels.json').set_index('molecule_id')
    if set(pred.index) != set(labels.index):
        raise ValueError('Missing query label')
    pred['truth'] = labels.smiles.map(lambda s: formula(s)[0])
    pred['outside_scored_windows'] = [labels.loc[m,'truth_metric_key'] not in
        possible_a.get(m,set()) | possible_b.get(m,set()) for m in pred.index]
    strata = {'all': pred, 'protonated_157_500':pred[pred.median_mass.between(157,500)],
              'outside_scored_windows':pred[pred.outside_scored_windows]}
    if paired:
        pred['base_miss'] = [labels.loc[m,'truth_metric_key'] not in baseline[m][1] for m in pred.index]
        m = pred[pred.base_miss]
        strata.update(base_misses=m, base_misses_157_500=m[m.median_mass.between(157,500)],
                      missed_in_base_and_scored_windows=m[m.outside_scored_windows])
    methods = ['sim_consensus', 'base_majority'] if paired else ['sim_consensus']
    report = {}
    for name, group in strata.items():
        report[name] = dict(n=len(group), protonated=int(group.protonated.sum()), methods={})
        for method in methods:
            active = group[method].ne('')
            correct = active & group[method].eq(group.truth)
            report[name]['methods'][method] = dict(proposed=int(active.sum()), formula_correct=int(correct.sum()))
    (validated/f'{panel}_{suffix}_scores.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=PANELS)
    p.add_argument('--paired', action='store_true')
    args = p.parse_args()
    print(json.dumps(run(args.panel, args.paired)))
