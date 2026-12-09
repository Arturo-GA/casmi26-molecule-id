"""Repeat the frozen botanical retrieval with precursor errors from Enveda's NP examples."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from formula_gate import HERE, PANELS, ROOT, PROTON, formula

sys.path[:0] = [str(ROOT/'exp05/competition_candidate'),str(ROOT/'exp05'),str(ROOT/'exp03')]
from evaluate_rescues import key
from occurrences import bound
from pf_index import search


SIGNS = {'[M+H]+':1, '[M-H]-':-1}


def calibration():
    repo = Path(r'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id')
    frame = pq.read_table(repo/'data/train.parquet',filters=[('ingest_lib','=','enveda-np-examples')],
        columns=['inchikey14','normalized_smiles','adduct','precursor_mz']).to_pandas()
    frame = frame[frame.adduct.isin(SIGNS)].copy()
    mass = frame.normalized_smiles.map(lambda s: formula(s)[1])
    theory = mass + frame.adduct.map(SIGNS)*PROTON
    frame['ppm'] = ((frame.precursor_mz-theory)/theory*1.e6).where(mass.gt(0))
    return frame.groupby(['inchikey14','adduct']).ppm.median().unstack('adduct')


def families(row):
    return frozenset(key(c['smiles']) for c in row['candidates'])


def main():
    rng = np.random.default_rng(20261208)
    donors = calibration()
    src = {s:pd.read_parquet(p/'blind/casmi_blind_panel.parquet') for s,p in PANELS.items()}
    data = ROOT/'exp05/competition_candidate/data'
    result_folder = HERE/'results/transfer_pf'
    result_folder.mkdir(parents=True,exist_ok=True)
    supported_donors = {}
    summary = []
    stable = Counter()
    for rep in range(13):
        with TemporaryDirectory(dir=result_folder) as tmp:
            temp = Path(tmp)
            panel_files = {}
            for panel, baseline in src.items():
                scans = baseline.copy()
                for mid,g in scans.groupby('molecule_id',sort=True):
                    modes = tuple(sorted(set(g.adduct)&SIGNS.keys()))
                    if not modes or not rep:
                        continue
                    if modes not in supported_donors:
                        supported_donors[modes] = donors[list(modes)].dropna()
                    rows = supported_donors[modes]
                    donor = rows.iloc[rng.integers(len(rows))]
                    ix = g.index[g.adduct.isin(modes)]
                    scans.loc[ix,'precursor_mz'] *= 1 + g.loc[ix,'adduct'].map(donor)*1.e-6
                panel_files[panel] = temp/f'{panel}.parquet'
                scans.to_parquet(panel_files[panel],index=False)
            shortlist = temp/'candidates.jsonl'
            with redirect_stdout(StringIO()):
                search(data,panel_files,temp)
                bound(data/'lotus_structures.parquet',temp/'coverage.jsonl',panel_files,data,
                      temp/'bound.json',shortlist)
            actual = {(r['panel'],r['molecule_id'],r['arm']):families(r) for r in
                      map(json.loads,shortlist.read_text(encoding='utf-8').splitlines()) if r['candidates']}
            if not rep:
                original = {(r['panel'],r['molecule_id'],r['arm']):families(r) for r in map(json.loads,
                    (ROOT/'exp05/full/candidate_windows.jsonl').read_text(encoding='utf-8').splitlines()) if r['candidates']}
                if actual != original:
                    raise ValueError('Zero perturbation fails to reproduce the original windows')
                frozen = actual
            rows = [{'panel':s,'molecule_id':m,'arm':a,'metric_keys':sorted(keys)}
                    for (s,m,a),keys in sorted(actual.items())]
            (result_folder/f'replicate_{rep:02d}.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
            summary.append(dict(replicate=rep,groups=len(actual),same_as_original=actual==frozen))
    all_labels = {s:pd.read_json(p/'labels.json').set_index('molecule_id').truth_metric_key for s,p in PANELS.items()}
    for rep_info in summary:
        rep = rep_info['replicate']
        rows = json.loads((result_folder/f'replicate_{rep:02d}.json').read_bytes())
        rep_info['panels'] = {}
        for s in PANELS:
            subset = [r for r in rows if r['panel']==s and r['arm']=='anchored']
            hits = [r for r in subset if all_labels[s][r['molecule_id']] in r['metric_keys']]
            for r in hits:
                if rep:
                    stable[r['molecule_id']] += 1
            rep_info['panels'][s] = dict(queries_with_candidates=len(subset),queries_with_truth=len(hits),
                 wrong_candidates=sum(len(r['metric_keys']) for r in subset)-len(hits))
    report = dict(seed=20261208,resamples=12,donors_by_adduct_pattern={','.join(k):len(v) for k,v in supported_donors.items()},
                  retained_correct_counts=dict(stable),replicates=summary)
    (result_folder/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({'retained':dict(stable),'all_unchanged':all(r['same_as_original'] for r in summary)}),flush=True)


if __name__ == '__main__':
    main()
