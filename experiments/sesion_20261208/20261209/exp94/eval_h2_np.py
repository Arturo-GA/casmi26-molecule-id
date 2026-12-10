"""EXP94: H2 head variants on the 250 Enveda NP examples (EXP92 replay) -> loss check (class-1-like).
Same logic as the p63 block of eval_h2.py (protection = library_max >= .8 or pre_n1c head differs from the base)."""
import json
from pathlib import Path
import pandas as pd
import eval_h2 as H

P = H.ROOT / 'exp92/np_out'
lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((H.ROOT / 'exp92/labels.json').read_bytes())}
base_l = pd.read_csv(P / 'submission_base0531.csv', dtype=str).set_index('molecule_id').smiles
e64_l = pd.read_csv(P / 'submission_exp64.csv', dtype=str).set_index('molecule_id').smiles
arm1_l = pd.read_csv(P / 'submission_arm1.csv', dtype=str).set_index('molecule_id').smiles
pre = pd.read_csv(Path('//wsl.localhost/Ubuntu-24.04/root/runs/np92/working/submission_pre_n1c.csv'), dtype=str).set_index('molecule_id').smiles
ev = pd.read_parquet(P / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
lib = ev.groupby('molecule_id').library_max.max().to_dict()
points = H.SC['_f3_spectra'](pd.read_parquet(H.ROOT / 'exp92/np_input/blind/casmi_blind_panel.parquet'))
rows = []
for mid in sorted(lab):
    ss = base_l[mid].split(';')
    base = [H.key(s) for s in ss]
    e64 = [H.key(s) for s in e64_l[mid].split(';')]
    prot = lib.get(mid, 0) >= .8 or H.key(pre[mid].split(';')[0]) != base[0]
    v = {} if prot else H.variants(ss[:9], points.get(mid, []))
    rec = dict(mid=mid, truth=lab[mid], protected=prot)
    for name, L in (('base', base), ('exp64', e64), ('arm1', [H.key(s) for s in arm1_l[mid].split(';')])):
        rec[name] = L.index(lab[mid]) + 1 if lab[mid] in L[:25] else 0
    for vn in H.VARS:
        Lf = H.rebuild(base, base, None, v.get(vn) if v else None)
        rec['fr_' + vn] = Lf.index(lab[mid]) + 1 if lab[mid] in Lf[:25] else 0
    rows.append(rec)
D = pd.DataFrame(rows)
D.to_csv(H.HERE / 'h2_np_ranks.csv', index=False)
for c in ['arm1', 'exp64'] + ['fr_' + v for v in H.VARS]:
    print(c, 'first lost', int(((D.base == 1) & (D[c] != 1)).sum()), 'gained', int(((D.base != 1) & (D[c] == 1)).sum()))
print('protected', int(D.protected.sum()), 'of', len(D))
