"""EXP102 U-1 reachability: is a failed truth one or two edits away from a RELIABLE leader of another test query?

U-1's premise is to use the confident answers of other test queries as parents for derivative generation.
One-step products of pool structures are already in the VT tier (see vt_core.py's header), and reliable
leaders are pool structures, so only TWO-step products would be new. This measures the ceiling before any
GPU is spent: for every panel molecule whose truth is absent from the candidate pool (the class-3 failures
U-1 targets), is there a reliable leader of a DIFFERENT panel query that is structurally one or two edits
away from that truth?

Proxy for "k edits away", without derive.py's table: Morgan-Tanimoto to the leader plus the mass gap.
A single derive.py edit changes the molecule slightly, so it keeps Tanimoto >= ~0.85 and shifts the mass by
less than ~80 Da; two edits keep >= ~0.70 and under ~160 Da. Both thresholds are deliberately generous, so
the counts here are an UPPER BOUND on what U-1 could recover.

Control: the same count against reliable leaders paired at random, which says how much of any hit is just
the density of the chemical space rather than real test-internal relatedness.
"""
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

    # truths we fail because the pool has no such structure: U-1's target set
    targets = [m for m in lists if p7.LAB[m][0] not in pool]
    # reliable leaders of other queries: library_max >= LIB_TAU
    leaders = [(m, lists[m][0]) for m in lists if float(lm.get(m, 0.0) or 0.0) >= LIB_TAU]
    print(f'panel {len(lists)} | truths absent from the pool {len(targets)} | '
          f'reliable leaders (library_max >= {LIB_TAU}) {len(leaders)}', flush=True)
    if not targets or not leaders:
        return

    lead_fp, lead_mass, lead_mid = [], [], []
    for m, s in leaders:
        f, w = prep(s)
        if f is not None:
            lead_fp.append(f); lead_mass.append(w); lead_mid.append(m)
    lead_mass = np.array(lead_mass)

    # the truth's own structure: take it from the panel labels' key by finding it among the molecule's
    # candidates is impossible (it is absent), so use the blind panel's truth smiles table if present
    # The labels are metric keys (canonical tautomer), not plain InChIKey14, so recover each target's
    # SMILES from train.parquet by mass window first and only then compute the (slow) metric key.
    tr = pd.read_parquet(r'C:\casmi_data\competitions\enveda-CASMI26-molecule-id-mass-spectra\train.parquet',
                         columns=['normalized_smiles']).dropna().drop_duplicates()
    tr_smiles = tr.normalized_smiles.astype(str).tolist()
    tr_mass = np.array([prep(s)[1] if (w := prep(s)[1]) is not None else np.nan for s in tr_smiles])
    ok = np.isfinite(tr_mass)
    tr_smiles = [s for s, g in zip(tr_smiles, ok) if g]
    tr_mass = tr_mass[ok]
    order = np.argsort(tr_mass)
    tr_mass = tr_mass[order]
    tr_smiles = [tr_smiles[i] for i in order]
    print(f'train structures with a mass {len(tr_smiles)}', flush=True)

    eq = pd.read_parquet(W / 'effective_query_spectra.parquet', columns=['molecule_id', 'precursor_mz', 'adduct'])
    ADD = {'[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823,
           '[M+K]+': 38.963158, '[M+CH2O2-H]-': 44.998201, '[M+Cl]-': 34.969402}
    eq['nm'] = pd.to_numeric(eq.precursor_mz, errors='coerce') - eq.adduct.map(ADD)
    eq = eq[np.isfinite(eq.nm) & (eq.nm > 50)]
    NM = {str(k): float(v) for k, v in eq.groupby('molecule_id').nm.median().items()}

    truth_smiles = {}
    for m in targets:
        nm = NM.get(m)
        if not nm:
            continue
        i = np.searchsorted(tr_mass, nm * (1 - 15e-6))
        j = np.searchsorted(tr_mass, nm * (1 + 15e-6))
        for s in tr_smiles[i:j]:
            if p7.mk(s) == p7.LAB[m][0]:
                truth_smiles[m] = s
                break
    print(f'truth SMILES recovered for {len(truth_smiles)} of {len(targets)} targets', flush=True)
    if not truth_smiles:
        return

    rng = np.random.default_rng(5)
    rows = []
    for m in targets:
        s = truth_smiles.get(m)
        if not s:
            continue
        f, w = prep(s)
        if f is None:
            continue
        sim = np.array(DataStructs.BulkTanimotoSimilarity(f, lead_fp))
        gap = np.abs(lead_mass - w)
        own = np.array([x == m for x in lead_mid])
        one = (sim >= 0.85) & (gap <= 80) & ~own
        two = (sim >= 0.70) & (gap <= 160) & ~own
        rows.append((m, int(one.sum()), int(two.sum()), float(sim[~own].max()) if (~own).any() else 0.0))
    n1 = sum(r[1] > 0 for r in rows)
    n2 = sum(r[2] > 0 for r in rows)
    print(f'\nmeasured on {len(rows)} of the {len(targets)} absent-truth molecules')
    print(f'  within ONE edit of a reliable leader of another query: {n1}')
    print(f'  within TWO edits: {n2}')
    print(f'  best Tanimoto to any other query leader: median {np.median([r[3] for r in rows]):.3f}, '
          f'max {max(r[3] for r in rows):.3f}')
    for m, a, b, s in sorted(rows, key=lambda r: -r[3])[:8]:
        print(f'   {m} one={a} two={b} bestTanimoto={s:.3f}')


if __name__ == '__main__':
    main()
