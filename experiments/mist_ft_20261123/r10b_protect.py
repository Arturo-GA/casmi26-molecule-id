"""MIST-VOTE on R10b: which leaders may the voter challenge? (addendum R10b of the protocol)

    .venv/Scripts/python.exe -X utf8 experiments/mist_ft_20261123/r10b_protect.py [ARM]
Protection rules use only files the notebook writes to its working folder (here: Codex's export of the same files):
  Q0 none | Q1 final leader != leader of submission_pre_apex_extlib.csv | Q2 final leader absent from that list |
  Q3 final leader != leader of submission_pre_n035net.csv.
A protected list keeps its leader (the tail fusion still applies). Everything is reported on Codex's calibration half
(choice) and confirmation half (reading), paired with the base lists, bootstrap 95 % interval.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FB = ROOT / 'experiments' / 'frigid_bench_20261123'
R = ROOT / 'experiments' / 'r10b_external_np_0501'
O = R / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
sys.path.insert(0, str(FB))
import mist_rank_score as MR  # noqa: E402

src = (ROOT / 'submissions' / 'hr_exactmass_0495' / 'mist_cell.py').read_text(encoding='utf-8')
ns = {}
exec(re.search(r'def _mist_order\(.*?\n\n\n', src, re.S).group(0), ns)
order = ns['_mist_order']
RNG = np.random.default_rng(20261123)


def ci(x):
    x = np.asarray(x, float)
    b = x[RNG.integers(0, len(x), (4000, len(x)))].mean(1)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def main():
    arm = sys.argv[1] if len(sys.argv) > 1 else 'M050'
    lab = pd.DataFrame(json.load(open(R / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8'))).set_index('molecule_id')
    rd = lambda f: pd.read_csv(O / f, dtype=str, keep_default_na=False).set_index('molecule_id').smiles
    fin, pre_lib, pre_net = rd('submission.csv'), rd('submission_pre_apex_extlib.csv'), rd('submission_pre_n035net.csv')
    lists = {m: s.split(';') for m, s in fin.items() if s}
    ev = pd.read_parquet(O / 'final_candidate_evidence.parquet', columns=['molecule_id', 'smiles', 'metric_key'])
    key_of = {(m, s): k for m, s, k in zip(ev.molecule_id, ev.smiles, ev.metric_key)}
    S = MR.mist_scores(lists, dict(np.load(HERE / 'results' / 'fp' / f'fp_R_{arm}.npz')))
    mols = sorted(lists)
    tp = {}
    for m in mols:
        pos = [i for i, s in enumerate(lists[m]) if key_of.get((m, s)) == lab.loc[m, 'key']]
        tp[m] = pos[0] if pos else None
    base = np.array([0.0 if tp[m] is None else 1.0 / (tp[m] + 1) for m in mols])
    lead = {m: lists[m][0] for m in mols}
    prot = {'Q0': {m: False for m in mols},
            'Q1': {m: lead[m] != pre_lib.get(m, '').split(';')[0] for m in mols},
            'Q2': {m: lead[m] not in set(pre_lib.get(m, '').split(';')) for m in mols},
            'Q3': {m: lead[m] != pre_net.get(m, '').split(';')[0] for m in mols}}
    split = np.array([lab.loc[m, 'split'] for m in mols])
    cohort = np.array([lab.loc[m, 'cohort'] for m in mols])
    isnp = np.array([lab.loc[m, 'np_status'] == 'natural_product' for m in mols])
    print(f'arm {arm} | lists {len(mols)} | base MRR {base.mean():.5f} | protected lists: ' + ', '.join(f"{q} {sum(prot[q].values())}" for q in prot))
    for q in ('Q1', 'Q2', 'Q3'):
        p = np.array([prot[q][m] for m in mols])
        print(f'   {q}: protected leaders correct {int((base[p] == 1).sum())} of {int(p.sum())} ({(base[p] == 1).mean():.1%}) | unprotected leaders correct {int((base[~p] == 1).sum())} of {int((~p).sum())} ({(base[~p] == 1).mean():.1%})')
    out = {}
    print('\nrule margin | calibration (n %d): delta [ci] +gained/-lost | confirmation (n %d): delta [ci] +gained/-lost | confirmation by cohort: new, R10, natural products'
          % (int((split == 'calibration').sum()), int((split == 'confirmation').sum())))
    for q in ('Q0', 'Q1', 'Q2', 'Q3'):
        for mode in ('swap', 'swap+safe'):
            for margin in (0.1, 0.2, 0.3):
                new, gained, lost = [], [], []
                for m in mols:
                    c = lists[m]
                    v = list(S[m][0][:10]) + [float('nan')] * max(len(c) - 10, 0)
                    o = list(range(len(c)))
                    if np.isfinite(S[m][0][:10]).sum() >= 2:
                        md = mode if not prot[q][m] else ('safe' if 'safe' in mode else None)
                        if md:
                            o = order(v[:len(c)], 10, 0.5, md, margin, 0.0)
                    t = tp[m]
                    new.append(0.0 if t is None else 1.0 / (o.index(t) + 1))
                    gained.append(o[0] != 0 and t is not None and o[0] == t)
                    lost.append(o[0] != 0 and t == 0)
                d = np.array(new) - base
                g, l = np.array(gained), np.array(lost)
                row = {}
                txt = f'{q} {mode:9s} {margin}'
                for name, mk in (('calibration', split == 'calibration'), ('confirmation', split == 'confirmation'), ('conf_new', (split == 'confirmation') & (cohort == 'new')),
                                 ('conf_r10', (split == 'confirmation') & (cohort != 'new')), ('conf_np', (split == 'confirmation') & isnp), ('all', np.ones(len(mols), bool))):
                    lo, hi = ci(d[mk])
                    row[name] = dict(n=int(mk.sum()), delta=float(d[mk].mean()), ci95=[lo, hi], gained=int(g[mk].sum()), lost=int(l[mk].sum()))
                    if name in ('calibration', 'confirmation'):
                        txt += f" | {d[mk].mean():+.4f} [{lo:+.4f},{hi:+.4f}] +{int(g[mk].sum())}/-{int(l[mk].sum())}"
                    elif name != 'all':
                        txt += f" | {d[mk].mean():+.4f} +{int(g[mk].sum())}/-{int(l[mk].sum())}"
                out[f'{q}|{mode}|{margin}'] = row
                print(txt)
    (HERE / 'results' / f'r10b_protect_{arm}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
