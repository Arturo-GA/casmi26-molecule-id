"""EXP86f: site-localisation scorer for sister-derived children (ModiFinder/Ascore-style, label-free).

For a child generated from a sister candidate P by modification Î” at site S:
  big   = the structure carrying the extra atoms (child if dir=+1, parent if dir=-1)
  M     = atoms of big that carry the modification (new atoms; for +2H/+H2O-type the mapped site atoms)
  spec_big / spec_small = query / sister spectrum (dir=+1), swapped for dir=-1.
Fragments of big (1 or 2 bond cuts). A fragment containing M is "shifted": in spec_small its
counterpart sits at m/z - |Î”|; a fragment without M sits at the same m/z. Each of the top peaks of
spec_big is explained by fragments; it scores +1 if some explaining fragment is confirmed in
spec_small at the predicted counterpart, -0.5 if explained but only the opposite counterpart is
present, 0 otherwise (sqrt-intensity weighted). Children of the same parent at different sites
differ exactly on site-determining ions.
Evaluation as frnet_pool.py: pool = children of the sisters' top-5 .531 candidates, control =
random same-panel sisters. Labels only for evaluation.
"""
import json, random, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from siblings import PANELS, COMPILED, MODS, canonical  # noqa: E402

K = 5
TOL = 0.01
HM = 1.007825
PROTON = 1.007276
MAXCUTS = 4000
TOPPEAKS = 40


def children_sites(parent_smiles, mod, direction, limit=400):
    m = Chem.MolFromSmiles(parent_smiles)
    if m is None:
        return {}
    out = {}
    for rxn in COMPILED[(mod, direction)]:
        try:
            prods = rxn.RunReactants((m,), maxProducts=limit)
        except Exception:
            continue
        for p in prods:
            p = p[0]
            try:
                Chem.SanitizeMol(p)
                s = Chem.MolToSmiles(p)
                k = canonical(s)
            except Exception:
                continue
            if not k or k in out:
                continue
            mapped = {a.GetIdx(): a.GetIntProp('react_atom_idx') for a in p.GetAtoms() if a.HasProp('react_atom_idx')}
            sites = [a.GetIdx() for a in p.GetAtoms() if a.HasProp('old_mapno')]
            if direction == 1:
                new = [a.GetIdx() for a in p.GetAtoms() if a.GetIdx() not in mapped]
                big, M = p, (new if new else sites)
            else:
                kept = set(mapped.values())
                removed = [a.GetIdx() for a in m.GetAtoms() if a.GetIdx() not in kept]
                big, M = m, (removed if removed else [mapped[i] for i in sites if i in mapped])
            if M:
                out[k] = (s, big.ToBinary(), sorted(M))
    return out


def atom_masses(mol):
    pt = Chem.GetPeriodicTable()
    return [pt.GetMostCommonIsotopeMass(a.GetSymbol()) + a.GetTotalNumHs() * HM for a in mol.GetAtoms()]


def fragments(big_bin, M):
    mol = Chem.Mol(big_bin)
    n = mol.GetNumAtoms()
    am = atom_masses(mol)
    adj = defaultdict(set)
    bonds = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[i].add(j); adj[j].add(i)
        if b.GetBondType() == Chem.BondType.SINGLE and not b.GetIsAromatic():
            bonds.append((i, j, b.IsInRing()))
    ri = mol.GetRingInfo()
    ring_of = defaultdict(set)
    for r, ring in enumerate(ri.BondRings()):
        for bi in ring:
            b = mol.GetBondWithIdx(bi)
            ring_of[(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx()))].add(r)
    cuts = [[(i, j)] for i, j, r in bonds if not r]
    acyc = [(i, j) for i, j, r in bonds if not r]
    ring_b = [(i, j) for i, j, r in bonds if r]
    for a in range(len(acyc)):
        for b in range(a + 1, len(acyc)):
            cuts.append([acyc[a], acyc[b]])
    for a in range(len(ring_b)):
        ka = (min(ring_b[a]), max(ring_b[a]))
        for b in range(a + 1, len(ring_b)):
            kb = (min(ring_b[b]), max(ring_b[b]))
            if ring_of[ka] & ring_of[kb]:
                cuts.append([ring_b[a], ring_b[b]])
    cuts = cuts[:MAXCUTS]
    Mset = set(M)
    total = sum(am)
    seen = {}
    for cut in cuts:
        cs = {frozenset(c) for c in cut}
        start = cut[0][0]
        comp, stack = {start}, [start]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in comp and frozenset((x, y)) not in cs:
                    comp.add(y); stack.append(y)
        if len(comp) == n:
            continue
        for part in (comp, set(range(n)) - comp):
            if len(part) < 3:
                continue
            key = frozenset(part)
            if key in seen:
                continue
            inter = len(part & Mset)
            if inter not in (0, len(Mset)):
                continue
            seen[key] = (sum(am[i] for i in part), inter > 0)
    return list(seen.values()), total


def load_spectra(folder):
    sp = pd.read_parquet(folder / 'blind/casmi_blind_panel.parquet')
    out = defaultdict(lambda: defaultdict(list))
    for r in sp.itertuples():
        mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
        if len(mz):
            out[r.molecule_id][r.adduct].append((mz, it / max(it.max(), 1e-9), float(r.precursor_mz)))
    return out


def merged(views):
    mz = np.concatenate([v[0] for v in views]); it = np.concatenate([v[1] for v in views])
    o = np.argsort(mz)
    return mz[o], it[o]


def has_peak(mz_sorted, x):
    j = np.searchsorted(mz_sorted, x)
    return any(0 <= k < len(mz_sorted) and abs(mz_sorted[k] - x) <= TOL for k in (j - 1, j))


def site_score(frags, shift, big_spec, small_spec, sign):
    bmz, bit = big_spec
    smz, _ = small_spec
    top = np.argsort(-bit)[:TOPPEAKS]
    fm = np.array([f[0] for f in frags]) if frags else np.zeros(0)
    fs = np.array([f[1] for f in frags], bool) if frags else np.zeros(0, bool)
    score = 0.0
    for i in top:
        x = bmz[i]
        w = np.sqrt(bit[i])
        best = 0.0
        for h in (-2, -1, 0, 1):
            ion = fm + h * HM + sign * PROTON
            hit = np.where(np.abs(ion - x) <= TOL)[0]
            for k in hit:
                pred = x - shift if fs[k] else x
                anti = x if fs[k] else x - shift
                if has_peak(smz, pred):
                    best = 1.0
                    break
                if has_peak(smz, anti):
                    best = min(best, -0.5) if best <= 0 else best
            if best == 1.0:
                break
        score += w * best
    return score


def work(task):
    name, q, arm, entries, qspec, sspecs, truth, qkeys, r0 = task
    pool, support, scores, per = {}, defaultdict(set), defaultdict(float), {}
    for s, mod, d, plist in entries:
        shift = MODS[mod]
        for adduct, qviews in qspec.items():
            if adduct not in sspecs[s]:
                continue
            sign = 1 if adduct.endswith('+') else -1
            qm, sm = merged(qviews), merged(sspecs[s][adduct])
            big_spec, small_spec = (qm, sm) if d == 1 else (sm, qm)
            for p in plist:
                for k, (smi, big, M) in children_sites(p, mod, d).items():
                    if k in qkeys:
                        continue
                    try:
                        frags, _ = fragments(big, M)
                    except Exception:
                        continue
                    sc = site_score(frags, shift, big_spec, small_spec, sign)
                    pool.setdefault(k, smi); support[k].add(s)
                    per[(k, s)] = max(per.get((k, s), -1e9), sc)
            break
    for (k, s), v in per.items():
        scores[k] += v
    if not pool:
        return dict(panel=name, mid=q, arm=arm, base_rank=r0, pool=0)
    keys = list(pool)

    def pos(keyf):
        if truth not in pool:
            return None
        t = keyf(truth)
        return 1 + sum(1 for k in keys if keyf(k) > t)
    return dict(panel=name, mid=q, arm=arm, base_rank=r0, pool=len(keys), truth_in_pool=truth in pool,
                pos_support=pos(lambda k: (len(support[k]),)),
                pos_site=pos(lambda k: (scores[k],)),
                pos_support_site=pos(lambda k: (len(support[k]), scores[k])),
                best_site_is_truth=max(keys, key=lambda k: scores[k]) == truth,
                best_supsite_is_truth=max(keys, key=lambda k: (len(support[k]), scores[k])) == truth,
                truth_site=scores.get(truth), top_site=max(scores.values()),
                best_site_key=max(keys, key=lambda k: (len(support[k]), scores[k])))


def main():
    L = pd.read_csv(HERE / 'links.csv')
    tasks = []
    for name, (folder, results) in PANELS.items():
        labels = {r['molecule_id']: r['truth_metric_key'] for r in json.loads((folder / 'labels.json').read_bytes())}
        base = pd.read_csv(results / 'replay_ranked.csv', dtype=str, keep_default_na=False).set_index('molecule_id').smiles
        lists = {m: s.split(';') for m, s in base.items()}
        spec = load_spectra(folder)
        mids = list(lists)
        rng = random.Random(8604)
        for q in mids:
            sub = L[(L.panel == name) & (L.q == q)]
            if sub.empty or q not in spec:
                continue
            qkeys = set(canonical(s) for s in lists[q])
            truth = labels[q]
            ql = [canonical(s) for s in lists[q]]
            r0 = ql.index(truth) + 1 if truth in ql[:25] else 0
            for arm in ('real', 'control'):
                entries, sspecs = [], {}
                for r in sub.itertuples():
                    s = r.s if arm == 'real' else rng.choice([m for m in mids if m not in (q, r.s) and m in spec])
                    entries.append((s, r.mod, int(r.dir), lists[s][:K]))
                    sspecs[s] = {a: v for a, v in spec[s].items()}
                if arm == 'control':
                    # control sisters must share an adduct with the query to be scored at all
                    for s in list(sspecs):
                        if not set(sspecs[s]) & set(spec[q]):
                            a0 = next(iter(spec[q]))
                            sspecs[s] = {a0: next(iter(spec[s].values()))}
                tasks.append((name, q, arm, entries, {a: v for a, v in spec[q].items()}, sspecs, truth, qkeys, r0))
    print('tasks', len(tasks), flush=True)
    with ProcessPoolExecutor(max_workers=14) as ex:
        rows = list(ex.map(work, tasks, chunksize=2))
    D = pd.DataFrame(rows)
    D.to_csv(HERE / 'site_score.csv', index=False)
    out = {}
    for arm, g in D.groupby('arm'):
        t = g[g.truth_in_pool.fillna(False).astype(bool)]
        o = dict(queries=int(len(g)), truth_in_pool=int(len(t)), misses_in_pool=int((t.base_rank == 0).sum()))
        for c in ('pos_support', 'pos_site', 'pos_support_site'):
            o[c] = dict(top1=int((t[c] <= 1).sum()), top3=int((t[c] <= 3).sum()), median=float(t[c].median()) if len(t) else None)
        o['best_site_is_truth'] = int(g.best_site_is_truth.fillna(False).sum())
        o['best_supsite_is_truth'] = int(g.best_supsite_is_truth.fillna(False).sum())
        out[arm] = o
    (HERE / 'site_score.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    print(json.dumps(out, indent=1))
    print(D[D.truth_in_pool.fillna(False).astype(bool) & (D.arm == 'real')][['panel', 'mid', 'base_rank', 'pool', 'pos_support', 'pos_site', 'pos_support_site', 'truth_site', 'top_site']].to_string())


if __name__ == '__main__':
    main()

