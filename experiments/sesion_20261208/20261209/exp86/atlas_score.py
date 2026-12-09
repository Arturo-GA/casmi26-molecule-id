"""EXP86e: order sister-children with cached public ICEBERG/GLACIER atlas windows (label-free).

For each query with sisters, children (K=5 sister parents) are grouped by their own formula; if a
cached atlas MGF exists for (child formula, query sign) the query spectrum is scored against the
whole window (all PubChem isomers) and each child gets its rank in that window. Child score:
best rank over models (iceberg, glacier); consensus flag when both models rank it <=5.
Policies:
  head2:  child with window rank 1 in both models and support>=1 goes to position 2
  head2s: same but also requires support>=2
  tail:   up to 3 children with window rank <=5 (best first) at positions 23-25
Control: random sisters (same mods). Labels only to evaluate.
"""
import json, os, random, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
os.environ.setdefault('NUMBA_CACHE_DIR', str(ROOT / 'exp64/numba_cache'))
sys.path.insert(0, str(HERE))
from siblings import PANELS, children, canonical  # noqa: E402
from atlas_cover import mgfs  # noqa: E402
sys.path.insert(0, str(ROOT / 'exp70'))
from cohort import first  # noqa: E402
from rank_panel import model_bank, common  # noqa: E402

K = 5
BANKS = {}


def bank(formula, sign, model):
    key = (formula, sign, model)
    if key not in BANKS:
        path = mgfs.get((formula, sign), {}).get(model)
        b = None
        if path:
            try:
                b, _ = model_bank(Path(path), formula, sign, model)
            except Exception as e:
                print('bank fail', formula, sign, model, e, flush=True)
        BANKS[key] = b
    return BANKS[key]


def formula_of(smi):
    m = Chem.MolFromSmiles(smi)
    return CalcMolFormula(m) if m else None


def window_ranks(formula, sign, view, neutral):
    out = {}
    cutoff = neutral + (1 if sign == 'pos' else -1) * first.PROTON - 1.5
    for model in ('iceberg', 'glacier'):
        b = bank(formula, sign, model)
        if b is None:
            continue
        raw, _ = common.query_ranks(b, view, cutoff)
        out[model] = {s if (len(str(s)) == 14 and str(s).isalpha() and str(s).isupper()) else canonical(s): r
                      for s, r in raw.items()}
    return out


def rr(r):
    return 1 / r if 1 <= r <= 25 else 0.0


def main():
    L = pd.read_csv(HERE / 'links.csv')
    rows = []
    for name, (folder, results) in PANELS.items():
        labels = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((folder / 'labels.json').read_bytes())}
        base = pd.read_csv(results / 'replay_ranked.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        lists = {m: s.split(';') for m, s in base.items()}
        frame = pd.read_parquet(folder / 'blind/casmi_blind_panel.parquet')
        mids = list(lists)
        rng = random.Random(8605)
        for q in mids:
            sub = L[(L.panel == name) & (L.q == q)]
            if sub.empty:
                continue
            qkeys = [canonical(s) for s in lists[q]]
            truth = labels[q]
            r0 = qkeys.index(truth) + 1 if truth in qkeys[:25] else 0
            views = {}
            for add, v in frame[frame.molecule_id == q].groupby('adduct'):
                sign = 'pos' if add.endswith('+') else 'neg'
                if add in (first.ADDUCT['pos'], first.ADDUCT['neg']):
                    views[sign] = v
            for arm in ('real', 'control'):
                pool, support = {}, defaultdict(set)
                for r in sub.itertuples():
                    s = r.s if arm == 'real' else rng.choice([m for m in mids if m not in (q, r.s)])
                    for p in lists[s][:K]:
                        for k, smi in children(p, r.mod, r.dir).items():
                            if k not in qkeys:
                                pool.setdefault(k, smi); support[k].add(s)
                byf = defaultdict(list)
                for k, smi in pool.items():
                    byf[formula_of(smi)].append(k)
                score = {}
                for f, ks in byf.items():
                    if f is None:
                        continue
                    for sign, view in views.items():
                        neutral = float(view.precursor_mz.median()) - (1 if sign == 'pos' else -1) * first.PROTON
                        wr = window_ranks(f, sign, view, neutral)
                        for k in ks:
                            ranks = [wr[m][k] for m in wr if k in wr[m]]
                            if ranks:
                                both1 = len(ranks) == 2 and max(ranks) == 1
                                cons5 = len(ranks) == 2 and max(ranks) <= 5
                                prev = score.get(k)
                                cand = (min(ranks), both1, cons5)
                                if prev is None or cand[0] < prev[0]:
                                    score[k] = cand
                scored = sorted(score, key=lambda k: (score[k][0], -len(support[k])))
                rec = dict(panel=name, mid=q, arm=arm, base_rank=r0, pool=len(pool), scored=len(scored),
                           truth_in_pool=truth in pool, truth_scored=truth in score,
                           truth_window_rank=score[truth][0] if truth in score else None,
                           truth_pos_scored=(scored.index(truth) + 1) if truth in score else None)
                # policies
                best = scored[0] if scored else None
                pol = {}
                pol['head2'] = best if best and score[best][1] else None
                pol['head2s'] = best if best and score[best][1] and len(support[best]) >= 2 else None
                for p, child in pol.items():
                    newr = r0
                    if child:
                        new = (qkeys[:1] + [child] + qkeys[1:])[:25]
                        newr = new.index(truth) + 1 if truth in new else 0
                    rec[p + '_fire'] = child is not None
                    rec[p + '_rank'] = newr
                tail = [k for k in scored if score[k][0] <= 5][:3]
                newr = r0
                if tail:
                    new = qkeys[:25 - len(tail)] + tail
                    newr = new.index(truth) + 1 if truth in new else 0
                rec['tail_fire'] = bool(tail); rec['tail_rank'] = newr
                rows.append(rec)
        print(name, 'done', len(BANKS), 'banks', flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(HERE / 'atlas_score.csv', index=False)
    out = {}
    for arm, g in D.groupby('arm'):
        o = dict(queries=int(len(g)), truth_in_pool=int(g.truth_in_pool.sum()), truth_scored=int(g.truth_scored.sum()),
                 truth_window_rank_le3=int((g.truth_window_rank.fillna(99) <= 3).sum()),
                 truth_pos_scored_le3=int((g.truth_pos_scored.fillna(99) <= 3).sum()))
        for p in ('head2', 'head2s', 'tail'):
            nr = g[p + '_rank']
            o[p] = dict(fired=int(g[p + '_fire'].sum()), rescues=int(((g.base_rank == 0) & (nr > 0)).sum()),
                        losses=int(((g.base_rank > 0) & (nr == 0)).sum()),
                        first_gain=int(((nr == 1) & (g.base_rank != 1)).sum()),
                        first_loss=int(((nr != 1) & (g.base_rank == 1)).sum()),
                        top3_new=int(((nr.between(1, 3)) & ~(g.base_rank.between(1, 3))).sum()),
                        top3_lost=int((~(nr.between(1, 3)) & (g.base_rank.between(1, 3))).sum()),
                        delta_mrr_over_294=round(float((nr.map(rr) - g.base_rank.map(rr)).sum() / 294), 5),
                        by_panel={pn: dict(gain=int(((gg[p + '_rank'] == 1) & (gg.base_rank != 1)).sum()),
                                           loss=int(((gg[p + '_rank'] != 1) & (gg.base_rank == 1)).sum()),
                                           d=round(float((gg[p + '_rank'].map(rr) - gg.base_rank.map(rr)).sum()), 4))
                                  for pn, gg in g.groupby('panel')})
        out[arm] = o
    (HERE / 'atlas_score.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
