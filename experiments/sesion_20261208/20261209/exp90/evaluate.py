"""EXP90 evaluation: pick the variant on CIeaD (unweighted mean delta vs Exp64, actual spectra), then report
it on every other panel and on the 357 with Enveda weights, family-bootstrap CI and donor control."""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp89'))
import ranker  # noqa: E402
import transport_finales as T  # noqa: E402  (imported by ranker)

rr = lambda r: 1.0 / r if r > 0 else 0.0


def main():
    D = pd.read_csv(HERE / 'aggregate_ranks.csv')
    V = [c for c in D.columns if c in ('cur', 'conshead') or c.startswith('sumlog_') or c.startswith('cons_')]
    A = D[D.arm == 'actual'].set_index('mid')
    C = D[D.arm == 'donor'].set_index('mid')
    ci = {v: float((A[A.panel == 'ciead'][v].map(rr) - A[A.panel == 'ciead'].exp64.map(rr)).mean()) for v in V}
    print('CIeaD selection:', {k: round(x, 5) for k, x in sorted(ci.items(), key=lambda t: -t[1])})
    best = max((v for v in V if v != 'cur'), key=lambda v: ci[v])
    M, wE = ranker.meta()
    res = dict(chosen=best, ciead=ci)
    for v in ('cur', best):
        for arm, X in (('actual', A), ('donor', C)):
            df = M.join(X[[v, 'exp64']].rename(columns={v: 'var'}), how='inner')
            out = {}
            for subset, mask in (('357', df.index == df.index), ('sin_rypar', df.panel != 'rypar'),
                                 ('confirm (sin CIeaD ni Rypar)', ~df.panel.isin(['ciead', 'rypar']))):
                s = T.summarize(df[mask], wE, 'var', ref='exp64')
                out[subset] = s
                print(f"{v:12s} {arm:6s} {subset:30s} n {s['n']} d {s['delta']:+.5f} {s['ci95']} 1st +{s['first_gain']}/-{s['first_loss']} resc {s['rescues']} loss {s['losses']}")
            per = {p: round(float((g['var'].map(rr) - g.exp64.map(rr)).mean()), 5) for p, g in df.groupby('panel')}
            print('   per panel (unweighted):', per)
            out['per_panel'] = per
            res[f'{v}|{arm}'] = out
    chk = M.join(A[['exp64']], how='inner')
    print('exp64 rank consistency with frozen ranks:', float((chk.exp64 == chk.actual_frnet_ice_tail_rank).mean()))
    (HERE / 'evaluate.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
