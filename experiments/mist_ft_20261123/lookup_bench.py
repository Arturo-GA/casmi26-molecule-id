"""MIST-FT: "recognition" bench - can the encoder name a known molecule out of the structures of its public training
library when the list of the pipeline does not contain it?

    .venv/Scripts/python.exe -X utf8 experiments/mist_ft_20261123/lookup_bench.py [ARM ...]
For every held-out molecule (true formula): candidates = the MassSpecGym training structures with the same formula
(public; 22.7 k structures); score = cosine between the bit probabilities and the candidate's Morgan-4096 bits.
Reports, per group and per exposure (true structure in MassSpecGym train or not): how often the best candidate is the
true structure, and for several score thresholds how many molecules get an inserted structure and how many of those
are right - i.e. what a rule "insert the best library structure when its score >= tau" would do, including on the
molecules whose true structure is NOT in the library (every insertion there is wrong).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FB = ROOT / 'experiments' / 'frigid_bench_20261123'


def main():
    arms = sys.argv[1:] or ['Z', 'M050', 'M']
    keys = pd.read_parquet(FB / 'results' / 'mist' / 'mist_ref_keys.parquet')
    lib = keys[(keys.source == 'msg') & (keys.split == 'train')].drop_duplicates('inchikey')
    by_form = defaultdict(list)
    for k, s in zip(lib.inchikey, lib.smiles):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        on = np.array(list(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096).GetOnBits()), np.int64)
        by_form[CalcMolFormula(m).replace('+', '').replace('-', '')].append((k, on))
    print('library structures', len(lib), '| distinct formulas', len(by_form))
    truth = pd.read_parquet(FB / 'private' / 'frigid_truth.parquet').set_index('molecule_id')
    fin = pd.read_parquet(FB / 'payload' / 'frigid_in.parquet').set_index('molecule_id')
    seen = set(lib.inchikey)
    out = {}
    for arm in arms:
        p = HERE / 'results' / 'fp' / f'fp_H_{arm}.npz'
        if not p.exists():
            continue
        z = np.load(p)
        sel = (z['tag'] == 'true') & z['ok']
        rows = []
        for mid, pr in zip(z['molecule_id'][sel], z['p_spec'][sel].astype(np.float32)):
            t = truth.loc[mid]
            f = CalcMolFormula(Chem.MolFromSmiles(t.smiles)).replace('+', '').replace('-', '')
            cands = by_form.get(f, [])
            nrm = float(np.linalg.norm(pr))
            sc = [(float(pr[on].sum() / max(nrm * np.sqrt(len(on)), 1e-9)), k) for k, on in cands if len(on)]
            sc.sort(reverse=True)
            rows.append(dict(molecule_id=mid, group=t.group, in_lib=t.ik14 in seen, n_cands=len(sc), best=sc[0][0] if sc else np.nan,
                             hit=bool(sc) and sc[0][1] == t.ik14, second=sc[1][0] if len(sc) > 1 else np.nan))
        d = pd.DataFrame(rows)
        print(f'\n################ arm {arm}: best MassSpecGym-train structure of the same formula')
        res = {}
        for name, m in (('np, true structure IN the library', (d.group == 'np') & d.in_lib), ('np, NOT in the library', (d.group == 'np') & ~d.in_lib),
                        ('e180 (never in the library)', d.group == 'e180')):
            g = d[m]
            line = f"  {name:36s} n {len(g):4d} | with candidates {int((g.n_cands > 0).sum()):4d} (median {g.n_cands.median():.0f}) | best is the true structure {int(g.hit.sum()):4d} ({g.hit.mean():.1%})"
            r = dict(n=int(len(g)), with_candidates=int((g.n_cands > 0).sum()), top1=float(g.hit.mean()))
            for tau in (0.7, 0.8, 0.85, 0.9, 0.95):
                s = g[g.best >= tau]
                r[f'tau{tau}'] = dict(inserted=int(len(s)), right=int(s.hit.sum()))
                line += f" | >= {tau}: {len(s)} inserted, {int(s.hit.sum())} right"
            res[name] = r
            print(line)
        out[arm] = res
    (HERE / 'results' / 'lookup_bench.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
