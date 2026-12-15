"""B0: scoring on this PC (the labels never leave it). Reads pod_out/ (downloaded from the pod) and private/panels.parquet.

    .venv\\Scripts\\python.exe -X utf8 experiments\\fp_sim_teacher_b0_20261207\\score.py
Metrics of PROTOCOL.txt section 6 and addendum A5, criterion of section 7 (decision panel P1 + P1b; MS against M; seed
noise = M2 against M):
  a) fingerprint: bits with p >= the arm's calibrated threshold (count-matched on timsTOF validation at the best step;
     public checkpoint Z: the step-0 threshold), Tanimoto with the true Morgan-4096 (radius 2);
  b) FRIGID: rank of the truth (first InChIKey block) among the formula-correct candidates ordered by Tanimoto to the
     INPUT fingerprint (frigid_gen.py order); first place and first 10;
  c) isomer bank: rank of the truth among the pool structures with the same formula, by cosine between the predicted
     probabilities and each candidate's bits; first place and MRR.
Paired bootstrap over molecules (4.000 resamples). Writes results/score.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
O = HERE / 'pod_out'
ARMS = ['Z', 'M', 'M2', 'MS', 'MSplus']
B, SEED = 4000, 20261207


def bits(smi):
    v = np.zeros(4096, bool)
    m = Chem.MolFromSmiles(smi)
    if m is not None:
        v[list(AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=4096).GetOnBits())] = True
    return v


def boot(d, rng):
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    m = d[idx].mean(1)
    return dict(n=int(len(d)), mean=float(d.mean()), ci95=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))])


def threshold(arm):
    if arm == 'Z':
        h = json.loads((O / 'runs' / 'M' / 'summary.json').read_text())['history'][0]
        return float(h['tims_val']['thr_count_matched'])
    s = json.loads((O / 'runs' / arm / 'summary.json').read_text())
    h = [r for r in s['history'] if r['step'] == s['best_step']][0]
    return float(h['tims_val']['thr_count_matched'])


def main():
    rng = np.random.default_rng(SEED)
    P = pd.read_parquet(HERE / 'private' / 'panels.parquet').set_index('molecule_id')
    truth = {m: bits(s) for m, s in P.smiles.items()}
    out = dict(thresholds={}, fingerprint={}, frigid={}, isomers={}, training={})

    # a) fingerprints
    fp = {}
    tani = {}
    for a in ARMS:
        f = O / 'io' / f'fp_{a}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        thr = threshold(a)
        out['thresholds'][a] = thr
        p = {str(m): z['p_spec'][i].astype(np.float32) for i, m in enumerate(z['molecule_id']) if z['ok'][i]}
        fp[a] = p
        t = {}
        for m, v in p.items():
            on, tb = v >= thr, truth[m]
            t[m] = (on & tb).sum() / max((on | tb).sum(), 1)
        tani[a] = pd.Series(t)
    for a, t in tani.items():
        out['fingerprint'][a] = {pan: dict(n=int(len(g)), mean=float(g.mean())) for pan, g in t.groupby(P.panel.reindex(t.index).values)}
    dec = P.index[P.panel.isin(['P1', 'P1b'])]
    p2 = P.index[P.panel == 'P2']

    def fp_pair(x, y, ids):
        ids = [m for m in ids if m in tani.get(x, {}) and m in tani.get(y, {})]
        return boot(tani[x][ids].values - tani[y][ids].values, rng) if ids else None
    out['fingerprint']['pairs'] = {f'{x}-{y}|{name}': fp_pair(x, y, ids) for x, y in (('MS', 'M'), ('M2', 'M'), ('MSplus', 'MS'), ('M', 'Z'), ('MS', 'Z'))
                                   for name, ids in (('P1+P1b', dec), ('P2', p2), ('P1', P.index[P.panel == 'P1']), ('P3', P.index[P.panel == 'P3']))}

    # b) FRIGID
    ranks = {}
    for g in ['M', 'M2', 'MS', 'MSplus', 'M_P2', 'MS_P2']:
        f = O / 'io' / f'gen_out_{g}.jsonl'
        if not f.exists():
            continue
        r = {}
        errs = 0
        for line in f.read_text().splitlines():
            j = json.loads(line)
            preds = [p for p in j['preds'] if p[3]] or j['preds']
            keys = [p[4] for p in preds]
            t = P.at[j['molecule_id'], 'ik14']
            r[j['molecule_id']] = keys.index(t) + 1 if t in keys else 0
            errs += 'error' in j
        ranks[g] = pd.Series(r)
        rr = ranks[g]
        out['frigid'][g] = dict(n=int(len(rr)), errors=errs, top1=float((rr == 1).mean()), top10=float(((rr >= 1) & (rr <= 10)).mean()),
                                top1_n=int((rr == 1).sum()), top10_n=int(((rr >= 1) & (rr <= 10)).sum()),
                                by_panel={pan: dict(n=int(len(x)), top1_n=int((x == 1).sum()), top10_n=int(((x >= 1) & (x <= 10)).sum()))
                                          for pan, x in rr.groupby(P.panel.reindex(rr.index).values)})
        h = P.heavy.reindex(rr.index)
        out['frigid'][g]['by_size'] = {lab: dict(n=int(m.sum()), top1_n=int((rr[m] == 1).sum()), top10_n=int(((rr[m] >= 1) & (rr[m] <= 10)).sum()))
                                       for lab, m in (('<=25', h <= 25), ('26-30', (h > 25) & (h <= 30)), ('>30', h > 30))}

    def gen_pair(x, y, k):
        if x not in ranks or y not in ranks:
            return None
        ids = sorted(set(ranks[x].index) & set(ranks[y].index))
        hx = ((ranks[x][ids] >= 1) & (ranks[x][ids] <= k)).astype(float)
        hy = ((ranks[y][ids] >= 1) & (ranks[y][ids] <= k)).astype(float)
        res = boot(hx.values - hy.values, rng)
        res.update(wins=int(((hx == 1) & (hy == 0)).sum()), losses=int(((hx == 0) & (hy == 1)).sum()))
        return res
    out['frigid']['pairs'] = {f'{x}-{y}|top{k}': gen_pair(x, y, k) for x, y in (('MS', 'M'), ('M2', 'M'), ('MSplus', 'MS'), ('MS_P2', 'M_P2')) for k in (1, 10)}

    # c) isomer bank (pool structures with the same formula)
    pool = pd.read_parquet(ROOT / 'experiments' / 'sigbench_20261202' / 'data' / 'aux' / 'pool_meta.parquet', columns=['key', 'smiles', 'formula'])
    pool['f'] = pool.formula.str.replace('+', '', regex=False).str.replace('-', '', regex=False)
    pool = pool.drop_duplicates('key')
    want = set(P.formula)
    cand = pool[pool.f.isin(want)]
    cfp = {k: bits(s) for k, s in zip(cand.key, cand.smiles)}
    groups = cand.groupby('f').key.apply(list).to_dict()
    bank = {}
    for a, p in fp.items():
        rk = {}
        for m, v in p.items():
            keys = list(dict.fromkeys(groups.get(P.at[m, 'formula'], []) + [P.at[m, 'ik14']]))
            Bm = np.stack([cfp.get(k, truth[m]) if k != P.at[m, 'ik14'] else truth[m] for k in keys]).astype(np.float32)
            sc = Bm @ v / (np.linalg.norm(Bm, axis=1) * np.linalg.norm(v) + 1e-9)
            rk[m] = (1 + int((sc > sc[keys.index(P.at[m, 'ik14'])]).sum()), len(keys))
        bank[a] = pd.DataFrame(rk, index=['rank', 'size']).T
    for a, d in bank.items():
        out['isomers'][a] = {pan: dict(n=int(len(g)), top1=float((g['rank'] == 1).mean()), mrr=float((1 / g['rank']).mean()), median_size=float(g['size'].median()))
                             for pan, g in d.groupby(P.panel.reindex(d.index).values)}
    if 'MS' in bank and 'M' in bank:
        ids = [m for m in dec if m in bank['MS'].index and m in bank['M'].index]
        out['isomers']['MS-M|P1+P1b|mrr'] = boot((1 / bank['MS'].loc[ids, 'rank']).values - (1 / bank['M'].loc[ids, 'rank']).values, rng)

    # training summaries
    for a in ARMS[1:]:
        f = O / 'runs' / a / 'summary.json'
        if f.exists():
            s = json.loads(f.read_text())
            h = [r for r in s['history'] if r['step'] == s['best_step']][0]
            out['training'][a] = dict(best_step=s['best_step'], total_steps=s['total_steps'], seconds=s['seconds'], batch_real=s['batch_real'], batch_sim=s['batch_sim'],
                                      tims_val_loss=h['tims_val']['loss'], tims_val_tani=h['tims_val']['tani'], msg_test_tani=h['msg_test']['tani'],
                                      sim_probe_tani=h.get('sim_probe', {}).get('tani'), start_msg_test_tani=s['history'][0]['msg_test']['tani'])
    for c in ('check_msg', 'check_parity'):
        f = O / 'io' / f'{c}.json'
        if f.exists():
            out[c] = json.loads(f.read_text())

    # criterion (section 7)
    g10 = out['frigid']['pairs'].get('MS-M|top10')
    n10 = out['frigid']['pairs'].get('M2-M|top10')
    fpp = out['fingerprint']['pairs'].get('MS-M|P1+P1b')
    grd = out['fingerprint']['pairs'].get('MS-M|P2')
    crit = {}
    if g10 and n10:
        crit['i'] = dict(ms_minus_m=g10['mean'], ci95=g10['ci95'], noise_abs=abs(n10['mean']),
                         ok=bool(g10['mean'] >= 0.03 and g10['ci95'][0] > 0 and g10['mean'] >= 2 * abs(n10['mean'])))
    if fpp:
        crit['ii'] = dict(ms_minus_m=fpp['mean'], ci95=fpp['ci95'], ok=bool(fpp['mean'] >= 0.02 and fpp['ci95'][0] > 0))
    if grd:
        crit['iii'] = dict(ms_minus_m=grd['mean'], ok=bool(grd['mean'] >= -0.02))
    crit['PASS'] = bool(all(crit.get(k, {}).get('ok', False) for k in ('i', 'ii', 'iii')))
    crit['closes_line_B'] = bool('i' in crit and not crit['i']['ok'])
    out['criterion'] = crit
    (HERE / 'results' / 'score.json').write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(dict(thresholds=out['thresholds'], fingerprint={k: v for k, v in out['fingerprint'].items() if k != 'pairs'}), indent=1))
    for k, v in out['fingerprint']['pairs'].items():
        if v:
            print(f"fp {k:22s} {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] n {v['n']}")
    for g, v in out['frigid'].items():
        if g != 'pairs':
            print(f"frigid {g:7s} n {v['n']} | top1 {v['top1_n']} ({v['top1']:.1%}) | top10 {v['top10_n']} ({v['top10']:.1%}) | errors {v['errors']} | size {v['by_size']}")
    for k, v in out['frigid']['pairs'].items():
        if v:
            print(f"frigid {k:16s} {v['mean']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] wins {v['wins']} losses {v['losses']}")
    for a, v in out['isomers'].items():
        print('isomers', a, v)
    print('criterion', json.dumps(crit))


if __name__ == '__main__':
    main()
