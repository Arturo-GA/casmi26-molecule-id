"""FRIGID-BENCH: score the generated candidates against the true structures (kept on this PC).

    .venv\\Scripts\\python.exe -X utf8 experiments\\frigid_bench_20261123\\score_frigid.py [results/gen_out.jsonl]
Per fingerprint variant and group: exact match (first InChIKey block) at 1 / 10 / any, similarity of the first
candidate to the answer, and the gates of the pre-registered protocol (similarity of the first candidate to the INPUT
fingerprint, heavy atoms). Writes results/score_frigid.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent


def wilson(k, n):
    if n == 0:
        return [float('nan')] * 2
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - h) / d), float((c + h) / d)]


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'results' / 'gen_out.jsonl'
    truth = pd.read_parquet(HERE / 'private' / 'frigid_truth.parquet').set_index('molecule_id')
    inp = pd.read_parquet(HERE / 'payload' / 'frigid_in.parquet').set_index('molecule_id')
    rows = []
    for l in src.read_text().splitlines():
        j = json.loads(l)
        t = truth.loc[j['molecule_id']]
        preds = [p for p in j['preds'] if p[3]] or j['preds']          # formula-matching candidates first, as the generator ranks them
        keys = [p[4] for p in preds]
        rank = keys.index(t.ik14) + 1 if t.ik14 in keys else 0
        tm = Chem.MolFromSmiles(t.smiles)
        tfp = AllChem.GetMorganFingerprintAsBitVect(tm, 2, nBits=4096)
        sim_truth = np.nan
        if preds:
            m = Chem.MolFromSmiles(preds[0][0])
            if m is not None:
                sim_truth = DataStructs.TanimotoSimilarity(tfp, AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096))
        rows.append(dict(molecule_id=j['molecule_id'], variant=j['variant'], group=t.group, heavy=int(inp.loc[j['molecule_id'], 'heavy_atoms']),
                         rank=rank, unique=j['unique'], formula_ok=j['formula_ok'], top_sim_input=preds[0][2] if preds else np.nan,
                         top_sim_truth=sim_truth, seconds=j['seconds'], error=j.get('error')))
    r = pd.DataFrame(rows)
    out = {}
    print('rows', len(r), '| errors', int(r.error.notna().sum()), '| seconds per row median', float(r.seconds.median()))
    for variant, dv in r.groupby('variant', sort=False):
        print(f'\n#### fingerprint variant: {variant}')
        for g, d in list(dv.groupby('group')) + [('all', dv)]:
            n = len(d)
            k1, k10, kany = int((d['rank'] == 1).sum()), int(((d['rank'] >= 1) & (d['rank'] <= 10)).sum()), int((d['rank'] >= 1).sum())
            res = dict(n=n, top1=k1 / n, top1_ci=wilson(k1, n), top10=k10 / n, any=kany / n, formula_ok_share=float((d.formula_ok > 0).mean()),
                       top_sim_truth_mean=float(d.top_sim_truth.mean()), unique_median=float(d.unique.median()))
            out[f'{variant}|{g}'] = res
            print(f"  {g:5s} n {n:3d} | exact first {res['top1']:.1%} [{res['top1_ci'][0]:.1%},{res['top1_ci'][1]:.1%}] | in first 10 {res['top10']:.1%} | anywhere {res['any']:.1%} "
                  f"| lists with a formula match {res['formula_ok_share']:.0%} | similarity of the first candidate to the answer {res['top_sim_truth_mean']:.2f}")
        if variant != 'true':
            print('   gates (first candidate, natural products / all):')
            for tau in (0.5, 0.6, 0.7, 0.8):
                for hmax in (30, 99):
                    line = []
                    for g, d in (('np', dv[dv.group == 'np']), ('all', dv)):
                        s = d[(d.top_sim_input >= tau) & (d.heavy <= hmax) & (d.formula_ok > 0)]
                        k = int((s['rank'] == 1).sum())
                        out[f'{variant}|gate{tau}|h{hmax}|{g}'] = dict(coverage=len(s) / max(len(d), 1), precision=k / max(len(s), 1), n=len(s), hits=k)
                        line.append(f"{g}: coverage {len(s) / max(len(d), 1):.0%}, precision {k}/{len(s)}")
                    print(f"     similarity to the input >= {tau}, heavy atoms <= {hmax}: " + ' | '.join(line))
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / 'score_frigid.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
