"""EXP94 (H2): FRNet seed ensemble inside Exp64, on the 357 panel queries.

Models: the public fr_model.pt (p) + our 3 seeds (exp94/models/s{1,2,3}.pt, trained without the 357 and the 250).
Head variants (same published linear head, protection, ICE fallback and tail as Exp64; lists rebuilt as in EXP90):
  cur      : public model only (published head; parity check)
  ens3     : mean raw logit of the 3 new seeds
  ens4     : mean raw logit of public + 3 seeds
  ens4_abs : ens4 head, but abstain (no FRNet promotion) unless every single model's own head agrees with it
Actual and donor-spectrum arms. Output: exp94/h2_ranks.csv; then eval with the private-profile weighting (exp93).
"""
import json, random, sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp53'))
import replicate as R  # noqa: E402
sys.path.insert(0, str(ROOT / 'exp90'))
sys.path.insert(0, str(ROOT / 'exp09/runtime'))
from metric_key import metric_key  # noqa: E402
key = lru_cache(maxsize=None)(metric_key)
torch.set_num_threads(14)
SC, FF, NETS, CFG = R.notebook_functions()
DOCS = SC['knowledge'](pd.read_parquet(R.DOCS, columns=['scorer_key', 'kingdoms', 'n_organisms', 'n_references']))
md = sys.modules['fr3to25_model']
for p in sorted((HERE / 'models').glob('s*.pt')):
    ck = torch.load(p, map_location='cpu', weights_only=True)
    a = ck['args']
    net = md.FRNet(d=int(a['d']), layers=int(a['layers']), no_frag=bool(a['no_frag']))
    net.load_state_dict(ck['state']); net.eval()
    NETS.append(net)
print('models', len(NETS), flush=True)
from aggregate import rebuild  # noqa: E402  (imports its own notebook functions; harmless)

VARS = ['cur', 'ens3', 'ens4', 'ens4_abs']
import os
LIMIT = int(os.environ.get('H2_LIMIT', '100000'))


def all_logits(ss, views):
    """per-model logits matrix [n_models, len(ss)]"""
    out = [[] for _ in NETS]
    for j in range(0, len(ss), 8):
        v, _, _ = SC['_f3_score_list'](FF, NETS, views, ss[j:j + 8])
        for k in range(len(NETS)):
            out[k].extend(float(z) if np.isfinite(z) else np.nan for z in v[k])
    return np.array(out)


def variants(ss, views):
    keys = [key(s) for s in ss]
    if len(ss) < 2 or not views or not all(keys) or len(set(keys)) != len(keys):
        return {}
    cache = {}

    def per_model(s, v):
        ck = (s, tuple((x.get('adduct'), x.get('mode'), len(x['mz']), float(np.sum(x['mz'])), float(np.sum(x['it']))) for x in v))
        if ck not in cache:
            cache[ck] = all_logits(list(s), v)
        return cache[ck]

    res, singles = {}, []
    combos = {'cur': [0], 'ens3': list(range(1, len(NETS))), 'ens4': list(range(len(NETS)))}
    for k in range(len(NETS)):
        combos[f'm{k}'] = [k]
    for name, idx in combos.items():
        new, _ = SC['head_from_views'](keys, ss, views, DOCS, np.asarray(CFG['coef']), CFG['options'], score_cb(idx, per_model))
        res[name] = new[0] if new != keys else None
    singles = [res[f'm{k}'] for k in range(len(NETS))]
    res['ens4_abs'] = res['ens4'] if res['ens4'] and all(s == res['ens4'] for s in singles) else None
    return {k: res[k] for k in VARS}


def score_cb(idx, per_model):
    def cb(s, v):
        with np.errstate(all='ignore'):
            m = np.nanmean(per_model(tuple(s), v)[idx], axis=0)
        return [None if np.isnan(x) else float(x) for x in m]
    return cb


VIEWS = {}


def main():
    rows = []
    src = {'rypar': 'exp03/panel', 'ciead': 'exp03/panel/ciead', 'myco': 'exp07/myco_panel'}
    blind = json.loads((ROOT / 'exp64/blind.json').read_bytes())
    for name in ('ciead', 'rypar', 'myco'):
        q, smiles, guard, donor = R.original(name)
        points = SC['_f3_spectra'](pd.read_parquet(q))
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / src[name] / 'labels.json').read_bytes())}
        for mid, ss in list(smiles.items())[:LIMIT]:
            it = blind[name][mid]
            for arm, sid in (('actual', mid), ('donor', donor.get(mid))):
                v = {} if it['protected'] else variants(ss[:9], points.get(sid, []))
                x = it['actual']['frnet_winner'] or it['ice']
                rec = dict(panel=name, mid=mid, arm=arm, truth=lab[mid], parity=(v.get('cur') == it[arm]['frnet_winner']) if v else True)
                base, e64 = it['baseline'], it['actual']['frnet_ice_tail']
                for vn in VARS:
                    y = (v.get(vn) if v else None) or it['ice']
                    L = rebuild(base, e64, x, y)
                    rec[vn] = L.index(lab[mid]) + 1 if lab[mid] in L[:25] else 0
                    yf = v.get(vn) if v else None
                    Lf = rebuild(base, base, None, yf)
                    rec['fr_' + vn] = Lf.index(lab[mid]) + 1 if lab[mid] in Lf[:25] else 0
                rec['exp64'] = e64.index(lab[mid]) + 1 if lab[mid] in e64[:25] else 0
                rec['base'] = base.index(lab[mid]) + 1 if lab[mid] in base[:25] else 0
                rows.append(rec)
        print(name, 'done', flush=True)
    P = ROOT / 'exp87/p63_out'
    base_l = pd.read_csv(P / 'submission_base0531.csv', dtype=str).set_index('molecule_id').smiles
    e64_l = pd.read_csv(P / 'submission_exp64.csv', dtype=str).set_index('molecule_id').smiles
    pre = pd.read_csv(P / 'submission_pre_n1c.csv', dtype=str).set_index('molecule_id').smiles
    ev = pd.read_parquet(P / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lib = ev.groupby('molecule_id').library_max.max().to_dict()
    points = SC['_f3_spectra'](pd.read_parquet(ROOT / 'exp83/replay/upload/casmi_blind_panel.parquet'))
    for name, lf in (('mfsa', 'exp29/labels.json'), ('mycoext', 'exp83/panel/labels.json')):
        lab = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((ROOT / lf).read_bytes())}
        mids = sorted(lab)
        rng = random.Random(9001)
        for mid in mids[:LIMIT]:
            ss = base_l[mid].split(';')
            base = [key(s) for s in ss]
            e64 = [key(s) for s in e64_l[mid].split(';')]
            prot = lib.get(mid, 0) >= .8 or key(pre[mid].split(';')[0]) != base[0]
            vc = {} if prot else variants(ss[:9], points.get(mid, []))
            x = e64[0] if e64[0] != base[0] else None
            ice = x if (x and x != (vc.get('cur') if vc else None)) else None
            for arm in ('actual', 'donor'):
                sid = mid if arm == 'actual' else rng.choice([m for m in mids if m != mid])
                v = vc if arm == 'actual' else ({} if prot else variants(ss[:9], points.get(sid, [])))
                rec = dict(panel=name, mid=mid, arm=arm, truth=lab[mid], parity=True)
                for vn in VARS:
                    y = (v.get(vn) if v else None) or ice
                    L = rebuild(base, e64, x, y)
                    rec[vn] = L.index(lab[mid]) + 1 if lab[mid] in L[:25] else 0
                    yf = v.get(vn) if v else None
                    Lf = rebuild(base, base, None, yf)
                    rec['fr_' + vn] = Lf.index(lab[mid]) + 1 if lab[mid] in Lf[:25] else 0
                rec['exp64'] = e64.index(lab[mid]) + 1 if lab[mid] in e64[:25] else 0
                rec['base'] = base.index(lab[mid]) + 1 if lab[mid] in base[:25] else 0
                rows.append(rec)
        print(name, 'done', flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(HERE / ('h2_ranks.csv' if LIMIT >= 100000 else 'h2_ranks_smoke.csv'), index=False)
    print('parity cur (294 actual):', D[(D.arm == 'actual') & D.panel.isin(['ciead', 'rypar', 'myco'])].parity.mean())


if __name__ == '__main__':
    main()

