"""EXP91: runner input for A / Z on the Exp64 final lists, negative spectra only ([M-H]-, formate).
Panels: np92 (250 Enveda NP examples, fresh replay) and p63 (MFSA + Myco-ext). Writes exp91/score_in/runner_<panel>_neg.json
and lists_<panel>.json ({mid: {'exp64': [smiles...], 'base': [...], 'truth': key, 'neg_only': bool}})."""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ADD = {'[M-H]-': '[M-H]-', '[M+CH2O2-H]-': '[M+CHO2]-', '[M+CHO2]-': '[M+CHO2]-'}
PANELS = {
    'np92': dict(sub=ROOT / 'exp92/np_out', spec=ROOT / 'exp92/np_input/blind/casmi_blind_panel.parquet',
                 labels=[ROOT / 'exp92/labels.json']),
    'p63': dict(sub=ROOT / 'exp87/p63_out', spec=ROOT / 'exp83/replay/upload/casmi_blind_panel.parquet',
                labels=[ROOT / 'exp29/labels.json', ROOT / 'exp83/panel/labels.json']),
}


def lists(p):
    d = pd.read_csv(p, keep_default_na=False)
    return {m: [s for s in str(x).split(';') if s][:25] for m, x in zip(d.molecule_id, d.smiles)}


def p294(out):
    """rypar/ciead/myco: candidates = .531 top-25 from the frozen evidence (Exp64 lists are not stored for these)."""
    src = [('exp03/panel', 'exp03/base531/results'), ('exp03/panel/ciead', 'exp03/base531/ciead/results'),
           ('exp07/myco_panel', 'exp07/base531/results')]
    jobs, meta = [], {}
    for pf, ef in src:
        lab = {r['molecule_id']: r for r in json.loads((ROOT / pf / 'labels.json').read_bytes())}
        ev = pd.read_parquet(ROOT / ef / 'frozen_candidate_evidence.parquet')
        ev = ev[ev.molecule_id.isin(lab) & ev.baseline_rank.between(1, 25)].sort_values(['molecule_id', 'baseline_rank'])
        L = ev.groupby('molecule_id').smiles.agg(list).to_dict()
        sp = pd.read_parquet(ROOT / pf / 'blind/casmi_blind_panel.parquet')
        for mid, g in sp[sp.molecule_id.isin(L)].groupby('molecule_id'):
            modes = set(g.ionization_mode.str.lower())
            meta[mid] = dict(base=L[mid], truth=lab[mid]['truth_metric_key'], neg_only='positive' not in modes, has_neg='negative' in modes)
            neg = g[g.adduct.isin(ADD) & g.ionization_mode.str.lower().eq('negative')]
            if neg.empty:
                continue
            specs = [dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities],
                          prec=float(r.precursor_mz), adduct=ADD[r.adduct], mode='negative', instrument=r.instrument_type,
                          ce_ev=[float(x) for x in (r.collision_energy_ev if r.collision_energy_ev is not None else [])],
                          ce_orig=r.collision_energy_orig, ce_units=r.collision_energy_orig_units)
                     for r in neg.itertuples()]
            jobs.append(dict(mid=mid, cands=L[mid], spectra=specs))
    (out / 'runner_p294_neg.json').write_text(json.dumps(jobs))
    (out / 'lists_p294.json').write_text(json.dumps(meta))
    print('p294 queries', len(meta), 'with neg spectra', len(jobs), 'neg-only', sum(m['neg_only'] for m in meta.values()),
          'cands', sum(len(j['cands']) for j in jobs))


def main():
    out = HERE / 'score_in'; out.mkdir(exist_ok=True)
    p294(out)
    for name, cfg in PANELS.items():
        if not (cfg['sub'] / 'submission_exp64.csv').exists():
            print(name, 'missing submissions'); continue
        lab = {}
        for f in cfg['labels']:
            lab.update({r['molecule_id']: r for r in json.loads(f.read_bytes())})
        L = {k: lists(cfg['sub'] / f'submission_{k}.csv') for k in ('exp64', 'base0531', 'arm1')}
        sp = pd.read_parquet(cfg['spec'])
        sp = sp[sp.molecule_id.isin(L['exp64'])]
        jobs, meta = [], {}
        for mid, g in sp.groupby('molecule_id'):
            modes = set(g.ionization_mode.str.lower())
            meta[mid] = dict(exp64=L['exp64'][mid], base=L['base0531'].get(mid, []), arm1=L['arm1'].get(mid, []),
                             truth=lab[mid]['truth_metric_key'], neg_only='positive' not in modes, has_neg='negative' in modes)
            neg = g[g.adduct.isin(ADD) & g.ionization_mode.str.lower().eq('negative')]
            if neg.empty:
                continue
            specs = [dict(mz=[float(x) for x in r.ms2_mzs], it=[float(x) for x in r.ms2_normalized_intensities],
                          prec=float(r.precursor_mz), adduct=ADD[r.adduct], mode='negative', instrument=r.instrument_type,
                          ce_ev=[float(x) for x in (r.collision_energy_ev if r.collision_energy_ev is not None else [])],
                          ce_orig=r.collision_energy_orig, ce_units=r.collision_energy_orig_units)
                     for r in neg.itertuples()]
            jobs.append(dict(mid=mid, cands=meta[mid]['exp64'], spectra=specs))
        (out / f'runner_{name}_neg.json').write_text(json.dumps(jobs))
        (out / f'lists_{name}.json').write_text(json.dumps(meta))
        print(name, 'queries', len(meta), 'with neg spectra', len(jobs), 'neg-only', sum(m['neg_only'] for m in meta.values()),
              'cands', sum(len(j['cands']) for j in jobs))


if __name__ == '__main__':
    main()
