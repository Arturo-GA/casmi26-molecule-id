"""FRIGID-BENCH / MIST as a voter: score every candidate of the pipeline lists with the public MIST fingerprint
(cosine between the bit probabilities, read with the candidate's own formula, and the candidate's Morgan-4096 bits)
and measure it against the truth kept on this PC.

    .venv/Scripts/python.exe -X utf8 experiments/frigid_bench_20261123/mist_rank_score.py [msg|canopus]
Benches: I (true structure among positional isomers), B (natural-product panel lists), E (clean enveda-180 lists),
A (R10 lists), C (visible test, no labels: agreement only). Every result is split by whether the true molecule has
real spectra in the public training data of the checkpoint (MassSpecGym train), because that is memory, not transfer.
Writes results/mist_rank_<ckpt>.json and private/mist_rank_<ckpt>_<SET>.parquet (per-candidate scores).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TIMS = ROOT / 'experiments' / 'ice_tims_20261123'
FT = ROOT / 'experiments' / 'ice_ft_own_20261123'
R10 = ROOT / 'experiments' / 'r10_r8_confirmation_0479_gpu'
sys.path.insert(0, str(TIMS))
from score import ci, rerank  # noqa: E402


def cand(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, None, None
    return (CalcMolFormula(m).replace('+', '').replace('-', ''), np.array(list(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096).GetOnBits()), np.int32),
            Chem.MolToInchiKey(m)[:14])


def mist_scores(lists, z):
    """lists: mol -> [smiles]; z: npz of mist_fp.py with tag = formula. -> mol -> (cosine per candidate, keys)."""
    pos = {(m, t): i for i, (m, t) in enumerate(zip(z['molecule_id'], z['tag'])) if z['ok'][i]}
    P = z['p_spec']
    out = {}
    for mol, sm in lists.items():
        sc, ks = np.full(len(sm), np.nan), []
        cache = {}
        for k, s in enumerate(sm):
            f, on, key = cand(s)
            ks.append(key)
            if f is None or (mol, f) not in pos or len(on) == 0:
                continue
            if f not in cache:
                p = P[pos[(mol, f)]].astype(np.float32)
                cache[f] = (p, float(np.linalg.norm(p)))
            p, nrm = cache[f]
            sc[k] = float(p[on].sum() / max(nrm * np.sqrt(len(on)), 1e-9))
        out[mol] = (sc, ks)
    return out


def standalone(S, tp):
    r = []
    for m, (sc, _) in S.items():
        t = tp.get(m)
        if t is None or not np.isfinite(sc[t]):
            continue
        v = np.where(np.isfinite(sc), sc, -np.inf)
        r.append(1 + int((v > v[t]).sum()) + (int((v == v[t]).sum()) - 1) / 2)
    r = np.array(r)
    if len(r) == 0:
        return dict(n=0)
    return dict(n=int(len(r)), top1=float((r <= 1).mean()), top3=float((r <= 3).mean()), mrr=float((1 / r).mean()))


def fusion(S, tp, mols, mode, n, w):
    base, new, gained, lost, changed = [], [], 0, 0, 0
    for m in mols:
        sc, _ = S[m]
        o = rerank(sc, n, w, mode)
        t = tp.get(m)
        base.append(0.0 if t is None else 1.0 / (t + 1))
        new.append(0.0 if t is None else 1.0 / (int(np.flatnonzero(o == t)[0]) + 1))
        if o[0] != 0:
            changed += 1
            gained += t is not None and o[0] == t
            lost += t == 0
    base, new = np.array(base), np.array(new)
    d = new - base
    return dict(mode=mode, n=n, w=w, base=float(base.mean()), mrr=float(new.mean()), delta=float(d.mean()), ci=ci(d), up=int((d > 1e-9).sum()), down=int((d < -1e-9).sum()),
                leaders_changed=changed, leader_gained=int(gained), leader_lost=int(lost))


def leader_rules(S, tp, mols):
    """Swap the leader for MIST's best candidate of the first 10 when it beats the leader by a margin."""
    rows = []
    for tau in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
        for dlt in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
            ch = g = l = 0
            for m in mols:
                sc, _ = S[m]
                v = sc[:10]
                if not np.isfinite(v[0]) or np.isfinite(v).sum() < 2:
                    continue
                b = int(np.nanargmax(v))
                if b != 0 and v[b] >= tau and v[b] - v[0] >= dlt:
                    ch += 1
                    t = tp.get(m)
                    g += t == b
                    l += t == 0
            rows.append(dict(tau=tau, delta=dlt, changed=ch, gained=g, lost=l))
    return rows


def report(name, S, tp, groups, out):
    mols = sorted(S)
    cov = float(np.mean([np.isfinite(S[m][0]).mean() for m in mols]))
    inlist = sum(tp.get(m) is not None for m in mols)
    print(f'\n#### {name}: lists {len(mols)} | answer in list {inlist} | candidates with a MIST score {cov:.1%}')
    res = dict(lists=len(mols), answer_in_list=inlist, coverage=cov)
    for gname, gset in groups.items():
        ms = [m for m in mols if m in gset]
        if not ms:
            continue
        b1 = np.mean([tp.get(m) == 0 for m in ms])
        st = standalone({m: S[m] for m in ms}, tp)
        f_safe = fusion(S, tp, ms, 'safe', 10, 0.5)
        f_free = fusion(S, tp, ms, 'free', 10, 0.5)
        f_free1 = fusion(S, tp, ms, 'free', 10, 1.0)
        res[gname] = dict(n=len(ms), leader_top1=float(b1), mist_alone=st, safe=f_safe, free=f_free, free_w1=f_free1, rules=leader_rules(S, tp, ms))
        print(f"  [{gname}] n {len(ms)} | list leader correct {b1:.1%} | MIST alone (answer in list, scored): top-1 {st.get('top1', float('nan')):.1%} top-3 {st.get('top3', float('nan')):.1%} MRR {st.get('mrr', float('nan')):.3f} (n {st['n']})")
        for f in (f_safe, f_free, f_free1):
            print(f"      fusion {f['mode']} N {f['n']} w {f['w']}: {f['base']:.4f} -> {f['mrr']:.4f} ({f['delta']:+.4f} [{f['ci'][0]:+.4f},{f['ci'][1]:+.4f}]) up/down {f['up']}/{f['down']} | leaders changed {f['leaders_changed']} (+{f['leader_gained']}/-{f['leader_lost']})")
        show = [r for r in res[gname]['rules'] if (r['tau'], r['delta']) in ((0.0, 0.0), (0.0, 0.1), (0.0, 0.2), (0.6, 0.1), (0.6, 0.2), (0.7, 0.2), (0.7, 0.3))]
        print('      leader swap rules (MIST best of the first 10; min score, min margin -> changed +gained/-lost): ' + ' | '.join(f"{r['tau']},{r['delta']}: {r['changed']} +{r['gained']}/-{r['lost']}" for r in show))
    out[name] = res


def main():
    ck = sys.argv[1] if len(sys.argv) > 1 else 'msg'
    keys = pd.read_parquet(HERE / 'results' / 'mist' / 'mist_ref_keys.parquet')
    seen = set(keys[(keys.source == 'msg') & (keys.split == 'train')].inchikey)
    out = {}

    def split_seen(truth_key):
        a = {m for m, k in truth_key.items() if k in seen}
        return {'all': set(truth_key), 'in MassSpecGym train': a, 'NOT in MassSpecGym train': set(truth_key) - a}

    def save(name, S, lists, tp):
        rows = [dict(molecule_id=m, pos=k, smiles=lists[m][k], key=S[m][1][k], mist=S[m][0][k], is_true=tp.get(m) == k) for m in S for k in range(len(lists[m]))]
        pd.DataFrame(rows).to_parquet(HERE / 'private' / f'mist_rank_{ck}_{name}.parquet', index=False)

    # ---- I: true structure among its positional isomers (random order: no list leader)
    p = HERE / 'results' / 'mist' / f'mist_{ck}_aug_ppm20.npz'
    if p.exists():
        z = dict(np.load(p))
        t = pd.read_parquet(FT / 'private' / 'I_truth.parquet').set_index('molecule_id')
        sub = pd.read_csv(FT / 'payload' / 'I_sub.csv')
        lists = {r.molecule_id: str(r.smiles).split(';') for r in sub.itertuples(index=False)}
        sel = z['tag'] == 'true'
        zz = dict(molecule_id=z['molecule_id'][sel], ok=z['ok'][sel], p_spec=z['p_spec'][sel])
        zz['tag'] = np.array([cand(lists[m][int(t.loc[m, 'pos'])])[0] for m in zz['molecule_id']])
        S = mist_scores(lists, zz)
        tp = {m: int(t.loc[m, 'pos']) for m in S}
        print('\n#### I: true structure among its positional isomers (no list order; chance in brackets)')
        res = {}
        for g in ('np', 'e180'):
            for sname, cond in (('all', lambda m: True), ('in MassSpecGym train', lambda m: t.loc[m, 'ik14'] in seen), ('NOT in MassSpecGym train', lambda m: t.loc[m, 'ik14'] not in seen)):
                ms = [m for m in S if t.loc[m, 'group'] == g and cond(m) and np.isfinite(S[m][0][tp[m]])]
                if not ms:
                    continue
                st = standalone({m: S[m] for m in ms}, tp)
                chance = float(np.mean([1 / len(lists[m]) for m in ms]))
                res[f'{g}|{sname}'] = dict(**st, chance_top1=chance)
                print(f"  {g:5s} {sname:26s} n {st['n']:4d} | top-1 {st['top1']:.1%} ({chance:.1%}) | top-3 {st['top3']:.1%} | MRR {st['mrr']:.3f}")
        out['I'] = res
        save('I', S, lists, tp)

    # ---- B: natural-product panel lists
    p = HERE / 'results' / 'mist' / f'rank_B_mist_{ck}_aug.npz'
    if p.exists():
        bl = pd.read_parquet(TIMS / 'private' / 'B_lists.parquet').sort_values(['molecule_id', 'pos'])
        lists = {m: g.smiles.tolist() for m, g in bl.groupby('molecule_id')}
        tp = {m: (int(g.pos[g.is_true].iloc[0]) if g.is_true.any() else None) for m, g in bl.groupby('molecule_id')}
        S = mist_scores(lists, dict(np.load(p)))
        tk = {}
        for m, g in bl.groupby('molecule_id'):
            tk[m] = cand(g.smiles[g.is_true].iloc[0])[2] if g.is_true.any() else None
        report('B (natural-product panel lists)', S, tp, split_seen(tk), out)
        save('B', S, lists, tp)

    # ---- E: clean enveda-180 lists
    p = HERE / 'results' / 'mist' / f'rank_E_mist_{ck}_aug.npz'
    if p.exists():
        el = pd.read_parquet(FT / 'private' / 'E_lists.parquet').sort_values(['molecule_id', 'pos'])
        lists = {m: g.smiles.tolist() for m, g in el.groupby('molecule_id')}
        tp = {m: (int(g.pos[g.is_true].iloc[0]) if g.is_true.any() else None) for m, g in el.groupby('molecule_id')}
        S = mist_scores(lists, dict(np.load(p)))
        tk = {m: (g.key[g.is_true].iloc[0] if g.is_true.any() else None) for m, g in el.groupby('molecule_id')}
        report('E (clean enveda-180 lists)', S, tp, split_seen(tk), out)
        save('E', S, lists, tp)

    # ---- A: R10 lists
    p = HERE / 'results' / 'mist' / f'rank_A_mist_{ck}_aug.npz'
    if p.exists():
        ckeys = json.load(open(R10 / 'post_run_candidate_keys.json'))
        labels = {d['molecule_id']: d for d in json.load(open(R10 / 'upload' / 'labels.json'))}
        sub = pd.read_csv(TIMS / 'payload' / 'A_sub.csv')
        lists = {r.molecule_id: str(r.smiles).split(';') for r in sub.itertuples(index=False)}
        tp = {}
        for m, sm in lists.items():
            pos = [i for i, s in enumerate(sm) if ckeys.get(s) == labels[m]['key']]
            tp[m] = pos[0] if pos else None
        S = mist_scores(lists, dict(np.load(p)))
        tk = {m: labels[m]['key'][:14] for m in lists}
        report('A (R10 lists, external spectra)', S, tp, split_seen(tk), out)
        save('A', S, lists, tp)

    # ---- C: visible test, no labels
    p = HERE / 'results' / 'mist' / f'rank_C_mist_{ck}_aug.npz'
    if p.exists():
        sub = pd.read_csv(TIMS / 'payload' / 'C_sub.csv')
        lists = {r.molecule_id: str(r.smiles).split(';') for r in sub.itertuples(index=False)}
        S = mist_scores(lists, dict(np.load(p)))
        save('C', S, lists, {})
        lead = np.array([S[m][0][0] for m in sorted(S)])
        best = np.array([np.nanmax(S[m][0][:10]) if np.isfinite(S[m][0][:10]).any() else np.nan for m in sorted(S)])
        arg = np.array([int(np.nanargmax(S[m][0][:10])) if np.isfinite(S[m][0][:10]).any() else -1 for m in sorted(S)])
        ok = np.isfinite(lead) & np.isfinite(best)
        print(f'\n#### C (visible test, no labels): lists {len(S)} | leader has a MIST score {np.isfinite(lead).mean():.1%}')
        print(f"  MIST prefers the list leader among the first 10: {np.mean(arg[ok] == 0):.1%} of {int(ok.sum())} | leader score quantiles 10/50/90: {np.round(np.nanquantile(lead, [0.1, 0.5, 0.9]), 3).tolist()}")
        for tau, dlt in ((0.0, 0.1), (0.0, 0.2), (0.6, 0.1), (0.6, 0.2), (0.7, 0.2), (0.7, 0.3)):
            n = int((ok & (arg != 0) & (best >= tau) & (best - lead >= dlt)).sum())
            print(f'  leader swap rule min score {tau}, margin {dlt}: would change {n} of {len(S)} leaders')
        out['C'] = dict(lists=len(S), leader_scored=float(np.isfinite(lead).mean()), mist_prefers_leader=float(np.mean(arg[ok] == 0)),
                        leader_score_quantiles=np.nanquantile(lead, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(), best_score_quantiles=np.nanquantile(best, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist())
    (HERE / 'results' / f'mist_rank_{ck}.json').write_text(json.dumps(out, indent=1, default=float), encoding='utf-8')


if __name__ == '__main__':
    main()
