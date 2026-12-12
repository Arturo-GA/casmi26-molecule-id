"""EXP102 U-1b: recover the 58 pool-absent panel truths from the channel records, then measure U-1's ceiling.

The 58 truths that our pool lacks are not train structures either (0 of 58 match train by any key), so
their SMILES come from the channel records of the replay: vt_lists.json (the virtual-NP tier's own
candidates) and pc_lists.json (the PubChem channel). That also answers a sharper question on the way:
how many of those 58 does the VT channel ALREADY generate, and for the right molecule?

Then, for each recovered truth, the U-1 question: is it one or two edits from a reliable leader
(library_max >= 0.80) of a DIFFERENT panel query? Proxy, generous on purpose so the count is an upper
bound: Tanimoto >= 0.85 and mass gap <= 80 Da for one edit, >= 0.70 and <= 160 Da for two.
Control: reliable leaders paired at random, to separate real test-internal kinship from mere density.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'exp101'))
import p7  # noqa: E402

W = ROOT / 'exp100/out/w_base'
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
LIB_TAU = 0.80


def prep(s):
    m = Chem.MolFromSmiles(s)
    return (GEN.GetFingerprint(m), float(ExactMolWt(m))) if m is not None else (None, None)


def main():
    sub = pd.read_csv(W / 'submission.csv', dtype=str, keep_default_na=False)
    lists = {m: [t for t in s.split(';') if t][:25] for m, s in sub.iloc[:, :2].values if m in p7.LAB}
    ev = pd.read_parquet(W / 'frozen_candidate_evidence.parquet', columns=['molecule_id', 'library_max'])
    lm = ev.groupby('molecule_id').library_max.max().to_dict()
    pool = set(pd.read_parquet(ROOT / 'research_wide/catalogue_inputs/casmi26-v2-pool/pool_meta.parquet',
                               columns=['key']).key.astype(str))
    targets = [m for m in lists if p7.LAB[m][0] not in pool]
    want = {p7.LAB[m][0]: m for m in targets}

    found, vt_own, vt_any = {}, set(), set()
    for fn in ('vt_lists.json', 'pc_lists.json'):
        rec = json.loads((W / fn).read_text())
        for mid, d in rec.items():
            if not isinstance(d, dict):
                continue
            keys, smis = d.get('keys') or [], d.get('smiles') or []
            for k, s in zip(keys, smis):
                if k in want:
                    found.setdefault(k, s)
                    if fn == 'vt_lists.json':
                        vt_any.add(k)
                        if want[k] == str(mid):
                            vt_own.add(k)
    print(f'panel 607 | truths absent from the pool {len(targets)} | reliable leaders {sum(1 for m in lists if float(lm.get(m, 0.0) or 0.0) >= LIB_TAU)}')
    print(f'truth SMILES recovered from the channel records: {len(found)} of {len(targets)}')
    print(f'  of those, the VT channel generated it for SOME molecule: {len(vt_any)}')
    print(f'  and generated it for ITS OWN molecule (a real reachable class-3 hit): {len(vt_own)}', flush=True)

    leaders = [(m, lists[m][0]) for m in lists if float(lm.get(m, 0.0) or 0.0) >= LIB_TAU]
    lfp, lmass, lmid = [], [], []
    for m, s in leaders:
        f, w = prep(s)
        if f is not None:
            lfp.append(f); lmass.append(w); lmid.append(m)
    lmass = np.array(lmass)

    rng = np.random.default_rng(5)
    rows, ctrl_one, ctrl_two = [], 0, 0
    for k, s in found.items():
        m = want[k]
        f, w = prep(s)
        if f is None:
            continue
        sim = np.array(DataStructs.BulkTanimotoSimilarity(f, lfp))
        gap = np.abs(lmass - w)
        own = np.array([x == m for x in lmid])
        one = (sim >= 0.85) & (gap <= 80) & ~own
        two = (sim >= 0.70) & (gap <= 160) & ~own
        rows.append((m, k, int(one.sum()), int(two.sum()), float(sim[~own].max())))
        # control: shuffle which leader mass goes with which fingerprint
        p = rng.permutation(len(lfp))
        ctrl_one += int(((sim >= 0.85) & (np.abs(lmass[p] - w) <= 80) & ~own).sum() > 0)
        ctrl_two += int(((sim >= 0.70) & (np.abs(lmass[p] - w) <= 160) & ~own).sum() > 0)
    n1 = sum(r[2] > 0 for r in rows)
    n2 = sum(r[3] > 0 for r in rows)
    print(f'\nmeasured on {len(rows)} truths')
    print(f'  within ONE edit of another query\'s reliable leader: {n1}   (shuffled control {ctrl_one})')
    print(f'  within TWO edits: {n2}   (shuffled control {ctrl_two})')
    if rows:
        print(f'  best Tanimoto to any other leader: median {np.median([r[4] for r in rows]):.3f}, '
              f'max {max(r[4] for r in rows):.3f}')
        for m, k, a, b, s in sorted(rows, key=lambda r: -r[4])[:10]:
            print(f'   {m} {k} one={a} two={b} bestTanimoto={s:.3f}')


if __name__ == '__main__':
    main()
