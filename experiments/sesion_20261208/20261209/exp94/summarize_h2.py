"""EXP94: summarize h2_ranks.csv with the private-profile weights of EXP93 (scenarios) and the donor control.
Comparisons: FRNet-only frame (arm-1 head): fr_<var> vs fr_cur; Exp64 frame: <var> vs cur."""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'exp93'))
import finales_escenario as F  # noqa: E402

T = pd.read_csv(HERE.parent / 'exp93/tabla_357.csv', index_col=0)
D = pd.read_csv(HERE / 'h2_ranks.csv')
prof = F.PROFILE
base_t = dict(polaridad=prof['polaridad_por_molecula'], via=prof['via_quimica']['privado'],
              bloque={k: v for k, v in prof['bloques_de_panel'].items() if k != 'nota'}, masa_bin={f'q{i}': 0.2 for i in range(5)})
W = {'uniforme': pd.Series(1 / len(T), index=T.index)}
for sc in ('base', 'estres'):
    W[sc] = F.rake(T, dict(clase=prof['novedad_clase']['escenarios'][sc], **base_t))
res = {}
for arm in ('actual', 'donor'):
    A = D[D.arm == arm].set_index('mid')
    df = T[['family', 'clase']].join(A, how='inner')
    for frame, ref, cols in (('brazo1', 'fr_cur', ['fr_ens3', 'fr_ens4', 'fr_ens4_abs']), ('exp64', 'cur', ['ens3', 'ens4', 'ens4_abs'])):
        for c in cols:
            x = df.copy(); x['baseline_rank'] = x[ref]
            for wn, w in W.items():
                res[f'{arm}/{frame}/{c}/{wn}'] = F.summarize(x, w, c)
(HERE / 'h2_summary.json').write_text(json.dumps(res, indent=1))
for k, v in res.items():
    print(k, v and (v['delta'], v['ci95'], v['first_gain'], -v['first_loss']))
