"""Measure catalogue novelty, mass-window coverage and paired top-25 rescues."""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

from build import HERE, ROOT, SOURCE
sys.path[:0] = [str(ROOT / 'exp03'), str(ROOT / 'exp11'), str(ROOT / 'exp16')]
from evaluate_rescues import evaluate, summarize
from formula_gate import BASE, PANELS, PROTON
from squares import digest
from rdkit import Chem
from rdkit.Chem import Descriptors


def score(panel):
    folder = HERE / panel
    path = folder / 'predictions.parquet'
    stamp = json.loads((folder / 'freeze.json').read_bytes())
    query = PANELS[panel] / 'blind/casmi_blind_panel.parquet'
    if digest(path) != stamp['output_sha'] or digest(query) != stamp['blind_sha'] or digest(SOURCE) != stamp['source_sha']:
        raise ValueError('Mismatch with frozen input')
    rows = pd.read_parquet(path)
    labels = pd.read_json(PANELS[panel] / 'labels.json').set_index('molecule_id')
    if rows.duplicated(['molecule_id','metric_key']).any() or not set(rows.molecule_id).issubset(labels.index):
        raise ValueError('Duplicate or unknown prediction')
    rows['rank_high'] = rows.groupby('molecule_id').supports.rank(ascending=False, method='max')
    truth = labels.truth_metric_key
    inside = set(pd.read_parquet(SOURCE, columns=['scorer_key']).scorer_key)
    if set(rows.metric_key) & inside:
        raise ValueError('Known source product retained')
    windows = pd.read_csv(ROOT / 'exp01/results/novel' / f'{panel}_window_truth.csv').set_index('molecule_id')
    missing = set(windows.index[windows[['ice_rank','lotus_rank']].isna().all(axis=1)])
    exact = rows[rows.metric_key.eq(rows.molecule_id.map(truth))].copy()
    exact['name'] = exact.molecule_id.map(labels.name)
    exact['outside_both'] = exact.molecule_id.isin(missing)
    exact.to_csv(folder / 'exact.csv', index=False)
    scans = pd.read_parquet(query)
    offsets = {'[M+H]+': PROTON, '[M-H]-': -PROTON, '[M+Na]+': 22.9892207,
               '[M+NH4]+': 18.0338256, '[M+K]+': 38.963158}
    scans = scans[scans.adduct.isin(offsets)].copy()
    scans['neutral'] = scans.precursor_mz - scans.adduct.map(offsets)
    truth_mass = labels.smiles.map(lambda s: Descriptors.ExactMolWt(Chem.MolFromSmiles(s)))
    ppm = 1e6 * (scans.neutral - scans.molecule_id.map(truth_mass)).abs() / scans.neutral
    possible = set(scans.loc[ppm.le(10), 'molecule_id'])
    unknown_source = set(truth.index[~truth.isin(inside)])
    counts = rows.groupby('molecule_id').size().reindex(truth.index, fill_value=0)
    leader = rows[rows.rank_high.eq(1)].assign(arm='series', rank=1)
    report = dict(queries=len(labels), eligible_mass=len(possible), missing_both=len(missing),
                  outside_source=len(unknown_source), outside_source_mass_ok=len(possible & unknown_source),
                  outside_source_and_windows_mass_ok=len(possible & unknown_source & missing),
                  proposed=len(rows), active=int(counts.gt(0).sum()), median=float(counts.median()),
                  p90=float(counts.quantile(0.9)), largest=int(counts.max()), exact=len(exact),
                  exact_outside_both=exact.loc[exact.outside_both,'name'].tolist(), unique_leaders=len(leader),
                  exact_unique_leaders=exact.loc[exact.rank_high.eq(1),'name'].tolist())
    basefile = BASE[panel] / 'replay_ranked.csv'
    receipt = BASE[panel] / 'replay_audit.json'
    if basefile.is_file() and receipt.is_file():
        audit = json.loads(receipt.read_bytes())
        if digest(basefile) != audit['final_sha'] or audit['query_sha'] != stamp['blind_sha']:
            raise ValueError('Mismatched base')
        result = evaluate(labels.reset_index(), pd.read_csv(basefile, keep_default_na=False), leader, ['series'])
        pairs = result[result.rule.eq('tail')]
        pairs.to_csv(folder / 'paired.csv', index=False)
        missed = set(pairs.loc[pairs.original_rank.eq(0), 'molecule_id'])
        report.update(vs_base=summarize(pairs), exact_in_missed=exact.loc[exact.molecule_id.isin(missed), 'name'].tolist(),
                      rescued_names=pairs.loc[pairs.original_rank.eq(0) & pairs.final_rank.gt(0),
                                              'molecule_id'].map(labels.name).tolist())
    (folder / 'scores.json').write_text(json.dumps(report, indent=2))
    print(panel, report, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=PANELS)
    score(p.parse_args().panel)
