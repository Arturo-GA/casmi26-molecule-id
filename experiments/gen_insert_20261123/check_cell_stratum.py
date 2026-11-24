"""GEN-INSERT, addendum 3: the notebook cell's own functions on panel R, restricted to the weak group.

    .venv/Scripts/python.exe -I -X utf8 experiments/gen_insert_20261123/check_cell_stratum.py
1. `_gen_stratum` taken from submissions/hr_exactmass_0495/gen_cell.py is run on a working folder built from Codex's
   R10b output (evidence table with library_max, the list before the external-library layer, a test table with the
   ionisation mode) and compared with the group computed independently in weak_group_r10b.py.
2. The rule that goes into the notebook (`_gen_merge`: gate 0.7, insert or move up to rank 2, at most 30 heavy atoms,
   32 samples, formula of the leader) is applied ONLY inside that group: paired MRR change on the real lists (all 1,312,
   the lists outside the group stay as they are), and gain with the answer removed.
Writes results/cell_stratum_r10b.json.
"""
import importlib.util
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location('gins_score', HERE / 'score.py')
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
RP = S.RP
O = RP / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
RNG = np.random.default_rng(20261124)
src = (ROOT / 'submissions' / 'hr_exactmass_0495' / 'gen_cell.py').read_text(encoding='utf-8')
ns = {}
exec(re.search(r'def _gen_merge\(.*?\n\n\n', src, re.S).group(0), ns)
exec(re.search(r'def _gen_stratum\(.*?\n\n\n', src, re.S).group(0), ns)
merge, stratum = ns['_gen_merge'], ns['_gen_stratum']


def ci(x):
    x = np.asarray(x, float)
    b = x[RNG.integers(0, len(x), (4000, len(x)))].mean(1)
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def heavy(s):
    m = Chem.MolFromSmiles(s)
    return m.GetNumHeavyAtoms() if m is not None else 999


def main():
    lab = pd.DataFrame(json.load(open(RP / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8'))).set_index('molecule_id')
    sub = pd.read_csv(O / 'submission.csv', dtype=str, keep_default_na=False)
    forms = pd.read_parquet(HERE / 'private' / 'formulas_R.parquet').set_index('molecule_id')
    # ---- 1. the cell's stratum function on a working folder with the notebook's file names
    w = Path(tempfile.mkdtemp(prefix='gins_stratum_'))
    shutil.copyfile(O / 'final_candidate_evidence.parquet', w / 'frozen_candidate_evidence.parquet')
    shutil.copyfile(O / 'submission_pre_apex_extlib.csv', w / 'submission_pre_apex_extlib.csv')
    t = pd.read_parquet(ROOT / 'experiments' / 'mist_ft_20261123' / 'payload' / 'R_test.parquet', columns=['molecule_id', 'adduct'])
    t['ionization_mode'] = np.where(t.adduct.astype(str).str.strip().str.endswith('+'), 'positive', 'negative')
    t.to_parquet(w / 'test.parquet', index=False)
    got, info = stratum(str(w), str(w / 'test.parquet'), list(sub.molecule_id), list(sub.smiles))
    ev = pd.read_parquet(O / 'final_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lm = ev.groupby('molecule_id').library_max.max().to_dict()
    pre = dict(pd.read_csv(O / 'submission_pre_apex_extlib.csv', dtype=str, keep_default_na=False).values)
    po = t.assign(p=t.ionization_mode == 'positive').groupby('molecule_id').p.all().to_dict()
    ref = {m for m, s in zip(sub.molecule_id, sub.smiles) if (not lm.get(m, 0.0) >= 0.825) and pre.get(m, s).split(';')[0] == s.split(';')[0] and bool(po.get(m, False))}
    print('stratum of the cell:', info, '| independent count', len(ref), '| identical sets:', got == ref)
    # the same folder after a tier that changed three of those lists: they must leave the group
    some = sorted(got)[:3]
    bv = sub.copy()
    sub2 = sub.copy()
    sub2.loc[sub2.molecule_id.isin(some), 'smiles'] = sub2.loc[sub2.molecule_id.isin(some), 'smiles'].map(lambda x: ';'.join(x.split(';')[:1] + ['C'] + x.split(';')[1:]))
    bv.to_csv(w / 'submission_before_vt.csv', index=False)
    got2, info2 = stratum(str(w), str(w / 'test.parquet'), list(sub2.molecule_id), list(sub2.smiles))
    print('with three lists changed by a later tier:', info2['size'], '| those three left the group:', not (set(some) & got2), '| the rest identical:', got2 == got - set(some))
    # without the evidence file: None (the cell then touches nothing in a scoring run)
    (w / 'frozen_candidate_evidence.parquet').unlink()
    print('evidence file missing ->', stratum(str(w), str(w / 'test.parquet'), list(sub.molecule_id), list(sub.smiles))[0])
    shutil.rmtree(w, ignore_errors=True)
    # ---- 2. the notebook rule inside the group
    L = pd.read_parquet(HERE / 'private' / 'lists_R.parquet').sort_values(['molecule_id', 'pos'])
    lists = {m: g.smiles.tolist() for m, g in L.groupby('molecule_id')}
    gen = S.load_gen('R')
    mols = sorted(lists)
    out = dict(stratum=info)
    for b in (1, 2):
        for promote, cap in ((True, 30), (False, 0)):
            d_real, d_sim, ins, pro, hits = [], [], 0, 0, 0
            for m in mols:
                lst = lists[m]
                t0 = None if forms.loc[m, 'tp'] < 0 else int(forms.loc[m, 'tp'])
                base = 0.0 if t0 is None else 1.0 / (t0 + 1)
                tk = {lab.loc[m, 'key'], lab.loc[m, 'plain_key']}
                if m not in got:
                    d_real.append(0.0)
                    d_sim.append(0.0)
                    continue
                keys = [S.cand_c(s)[2] for s in lst]
                rec = gen.get((m, 'M050', forms.loc[m, 'F1']))
                new = lst
                if rec is not None:
                    preds = [[smi, cb, tani, True, key] for tani, cb, smi, key in S.ranked(rec, b)]
                    new, act = merge(lst, keys, preds, 0.7, 'sim', promote, cap, heavy)
                    ins += act == 'inserted'
                    pro += act == 'promoted'
                rr = 0.0
                for i, s in enumerate(new):
                    if (s in lst and t0 is not None and lst.index(s) == t0) or (s not in lst and S.cand_c(s)[2] in tk):
                        rr = 1.0 / (i + 1)
                        break
                d_real.append(rr - base)
                if t0 is not None:
                    l2, k2, f = [s for i, s in enumerate(lst) if i != t0], [x for i, x in enumerate(keys) if i != t0], forms.loc[m, 'F1s']
                else:
                    l2, k2, f = lst, keys, forms.loc[m, 'F1']
                rec = gen.get((m, 'M050', f)) if isinstance(f, str) else None
                rr2 = 0.0
                if rec is not None and len(l2) >= 2:
                    preds = [[smi, cb, tani, True, key] for tani, cb, smi, key in S.ranked(rec, b)]
                    new2, _ = merge(l2, k2, preds, 0.7, 'sim', promote, cap, heavy)
                    for i, s in enumerate(new2):
                        if s not in l2 and S.cand_c(s)[2] in tk:
                            rr2 = 1.0 / (i + 1)
                            hits += 1
                            break
                d_sim.append(rr2)
            d_real, d_sim = np.array(d_real), np.array(d_sim)
            name = f"{32 * b} samples, {'insert or move up, <= 30 heavy atoms' if promote else 'insert only, no size cap'}"
            npm = np.array([lab.loc[m, 'np_status'] == 'natural_product' for m in mols])
            out[name] = dict(inserted=int(ins), moved_up=int(pro), real_all_lists=float(d_real.mean()), real_ci=ci(d_real), up=int((d_real > 1e-9).sum()), down=int((d_real < -1e-9).sum()),
                             real_natural_products=float(d_real[npm].mean()), real_np_ci=ci(d_real[npm]), sim_hits=int(hits), sim_gain_all_lists=float(d_sim.mean()), sim_ci=ci(d_sim))
            r = out[name]
            print(f"  {name:52s} | real lists (all 1312; only the group changes): inserted {ins}, moved up {pro}, delta {r['real_all_lists']:+.5f} [{r['real_ci'][0]:+.5f},{r['real_ci'][1]:+.5f}] up {r['up']} / down {r['down']}"
                  f" | natural products {r['real_natural_products']:+.5f} [{r['real_np_ci'][0]:+.5f},{r['real_np_ci'][1]:+.5f}] | answer removed: hits {hits}, gain {r['sim_gain_all_lists']:+.4f} [{r['sim_ci'][0]:+.4f},{r['sim_ci'][1]:+.4f}]")
    (HERE / 'results' / 'cell_stratum_r10b.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
