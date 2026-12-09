"""EXP90: 'aggregate before ranking' variants of the FRNet head inside Exp64.

The published FRNet head (exp53) scores the top-9 on ONE merged spectrum per mode (fragfeat.merge_spectra,
TOL 0.005 Da, mean intensity over energies) plus per-adduct merged views, then a fixed linear head.
Variants (label-free):
  cur      : the published head (parity with exp53 *_blind.json)
  sumlog_m : FRNet on every single spectrum; log-softmax over the top-9 per spectrum; sum over spectra;
             promote argmax to the head if it is not rank 1 and beats rank 1 by > m
  cons_m   : one consensus spectrum per molecule (all energies/adducts of a mode, 10 ppm clustering,
             intensity summed then base-normalised), single logit; promote if gap over rank 1 > m
  conshead : published linear head with the merged view replaced by the 10 ppm consensus
Exp64 lists are rebuilt with the variant FRNet winner (ICE fallback and tail unchanged, protection unchanged).
Selection on CIeaD only; confirmation on Rypar, Myco, MFSA, Myco-ext; donor-spectrum control; Enveda weights.
"""
import json, sys, random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp53'))
import replicate as R  # noqa: E402
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
key = lru_cache(maxsize=None)(metric_key)
torch.set_num_threads(14)
SC, FF, NETS, CFG = R.notebook_functions()
DOCS = SC['knowledge'](pd.read_parquet(R.DOCS, columns=['scorer_key', 'kingdoms', 'n_organisms', 'n_references']))
SUMLOG_M = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
CONS_M = (0.0, 0.5, 1.0, 2.0, 3.0)


def logits(ss, views):
    out = []
    for j in range(0, len(ss), 8):
        v, _, _ = SC['_f3_score_list'](FF, NETS, views, ss[j:j + 8])
        out.extend(float(z) if np.isfinite(z) else np.nan for z in v[0])
    return np.array(out)


def consensus(views, ppm=10.0):
    out = []
    for mode in (1, -1):
        vs = [v for v in views if v['mode'] == mode]
        if not vs:
            continue
        mz = np.concatenate([np.asarray(v['mz'], float) for v in vs])
        it = np.concatenate([np.asarray(v['it'], float) / max(np.max(v['it']), 1e-12) for v in vs])
        o = np.argsort(mz); mz, it = mz[o], it[o]
        grp = np.concatenate([[0], np.cumsum(np.diff(mz) > ppm * 1e-6 * mz[1:])]) if len(mz) else np.zeros(0, int)
        gm = np.bincount(grp, weights=mz * it) / np.maximum(np.bincount(grp, weights=it), 1e-12)
        gi = np.bincount(grp, weights=it)
        out.append(dict(mz=gm, it=gi / gi.max(), adduct=vs[0]['adduct'], mode=mode, prec=max(v['prec'] for v in vs)))
    return out


def head_with(keys, ss, views, merged_override=None):
    """Published head; optionally the 'merged' group uses the consensus spectra."""
    def score(s, v):
        r = logits(s, v)
        return [None if np.isnan(x) else float(x) for x in r]
    if merged_override is None:
        new, _ = SC['head_from_views'](keys, ss, views, DOCS, np.asarray(CFG['coef']), CFG['options'], score)
    else:
        groups = {'merged': merged_override}
        adducts = list(dict.fromkeys(v['adduct'] for v in views))
        if len(adducts) > 1:
            groups.update({ad: [v for v in views if v['adduct'] == ad] for ad in adducts})
        scores = {lab: dict(zip(ss, score(ss, vv))) for lab, vv in groups.items()}
        mat = SC['candidate_matrix'](keys[:len(ss)], ss, scores, DOCS)
        new = SC['apply'](keys, mat, np.asarray(CFG['coef']), CFG['options'])
    return new[0] if new != keys else None


def variants(ss, views):
    keys = [key(s) for s in ss]
    if len(ss) < 2 or not views or not all(keys) or len(set(keys)) != len(keys):
        return {}
    res = {'cur': head_with(keys, ss, views)}
    per = [logits(ss, [v]) for v in views]
    S = np.zeros(len(ss))
    for p in per:
        if np.isfinite(p).sum() < 2:
            continue
        q = np.where(np.isfinite(p), p, np.nanmin(p))
        S += q - (np.log(np.exp(q - q.max()).sum()) + q.max())
    best = int(np.argmax(S))
    for m in SUMLOG_M:
        res[f'sumlog_{m}'] = keys[best] if best > 0 and S[best] - S[0] > m else None
    cons = consensus(views)
    c = logits(ss, cons) if cons else np.full(len(ss), np.nan)
    if np.isfinite(c).any() and np.isfinite(c[0]):
        b = int(np.nanargmax(c))
        for m in CONS_M:
            res[f'cons_{m}'] = keys[b] if b > 0 and c[b] - c[0] > m else None
    else:
        for m in CONS_M:
            res[f'cons_{m}'] = None
    res['conshead'] = head_with(keys, ss, views, cons) if cons else None
    return res


def rebuild(base, exp64, x_head, y_head):
    """Exp64 list with its promoted head x replaced by y (x restored to its base position)."""
    L = list(exp64)
    if x_head and x_head != base[0] and x_head in L:
        L.remove(x_head)
        i = base.index(x_head) if x_head in base else len(L)
        L.insert(min(i, len(L)), x_head)
        if L[0] != base[0] and base[0] in L:
            L.remove(base[0]); L.insert(0, base[0])
    if y_head and y_head in L and L[0] != y_head:
        L.remove(y_head); L.insert(0, y_head)
    elif y_head and y_head not in L:
        L = [y_head] + L[:24]
    return L


def panel_294(name):
    q, smiles, guard, donor = R.original(name)
    points = SC['_f3_spectra'](pd.read_parquet(q))
    item = json.loads((ROOT / 'exp64/blind.json').read_bytes())[name]
    lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / R.PANELS[name][0] / 'labels.json').read_bytes())} \
        if hasattr(R, 'PANELS') and name in R.PANELS else None
    return q, smiles, guard, donor, points, item


def main():
    rows = []
    src = {'rypar': 'exp03/panel', 'ciead': 'exp03/panel/ciead', 'myco': 'exp07/myco_panel'}
    blind = json.loads((ROOT / 'exp64/blind.json').read_bytes())
    for name in ('ciead', 'rypar', 'myco'):
        q, smiles, guard, donor = R.original(name)
        points = SC['_f3_spectra'](pd.read_parquet(q))
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / src[name] / 'labels.json').read_bytes())}
        for mid, ss in smiles.items():
            it = blind[name][mid]
            for arm, sid in (('actual', mid), ('donor', donor.get(mid))):
                v = {} if it['protected'] else variants(ss[:9], points.get(sid, []))
                x = it['actual']['frnet_winner'] or it['ice']
                rec = dict(panel=name, mid=mid, arm=arm, truth=lab[mid], parity=(v.get('cur') == it[arm]['frnet_winner']) if v else True)
                base, e64 = it['baseline'], it['actual']['frnet_ice_tail']
                for vn in ['cur', *[f'sumlog_{m}' for m in SUMLOG_M], *[f'cons_{m}' for m in CONS_M], 'conshead']:
                    y = (v.get(vn) if v else None) or it['ice']
                    L = rebuild(base, e64, x, y)
                    rec[vn] = L.index(lab[mid]) + 1 if lab[mid] in L[:25] else 0
                rec['exp64'] = e64.index(lab[mid]) + 1 if lab[mid] in e64[:25] else 0
                rows.append(rec)
        print(name, 'done', flush=True)
    # p63 panels from the local EXP87 run
    P = ROOT / 'exp87/p63_out'
    base_l = pd.read_csv(P / 'submission_base0531.csv', dtype=str).set_index('molecule_id').smiles
    e64_l = pd.read_csv(P / 'submission_exp64.csv', dtype=str).set_index('molecule_id').smiles
    pre = pd.read_csv(P / 'submission_pre_n1c.csv', dtype=str).set_index('molecule_id').smiles
    ev = pd.read_parquet(P / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lib = ev.groupby('molecule_id').library_max.max().to_dict()
    sp = pd.read_parquet(ROOT / 'exp83/replay/upload/casmi_blind_panel.parquet')
    points = SC['_f3_spectra'](sp)
    for name, lf in (('mfsa', 'exp29/labels.json'), ('mycoext', 'exp83/panel/labels.json')):
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / lf).read_bytes())}
        mids = sorted(lab)
        rng = random.Random(9001)
        for mid in mids:
            ss = base_l[mid].split(';')
            base = [key(s) for s in ss]
            e64 = [key(s) for s in e64_l[mid].split(';')]
            prot = lib.get(mid, 0) >= .8 or key(pre[mid].split(';')[0]) != base[0]
            vc = {} if prot else variants(ss[:9], points.get(mid, []))
            fr_cur = vc.get('cur') if vc else None
            x = e64[0] if e64[0] != base[0] else None
            ice = x if (x and x != fr_cur) else None
            for arm in ('actual', 'donor'):
                sid = mid if arm == 'actual' else rng.choice([m for m in mids if m != mid])
                v = vc if arm == 'actual' else ({} if prot else variants(ss[:9], points.get(sid, [])))
                rec = dict(panel=name, mid=mid, arm=arm, truth=lab[mid], parity=True)
                for vn in ['cur', *[f'sumlog_{m}' for m in SUMLOG_M], *[f'cons_{m}' for m in CONS_M], 'conshead']:
                    y = (v.get(vn) if v else None) or ice
                    L = rebuild(base, e64, x, y)
                    rec[vn] = L.index(lab[mid]) + 1 if lab[mid] in L[:25] else 0
                rec['exp64'] = e64.index(lab[mid]) + 1 if lab[mid] in e64[:25] else 0
                rows.append(rec)
        print(name, 'done', flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(HERE / 'aggregate_ranks.csv', index=False)
    print('parity of cur with exp53 (294, actual):', D[(D.arm == 'actual') & D.panel.isin(['ciead', 'rypar', 'myco'])].parity.mean())


if __name__ == '__main__':
    main()
