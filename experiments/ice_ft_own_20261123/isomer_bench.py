"""ICE-FT: close-isomer bench. For held-out timsTOF molecules (never seen by my fine-tune), build positional isomers
by walking ONE terminal substituent (OH, CH3, OCH3 carbon, NH2, halogen) to another position, same formula. The
forward model must put the true structure above those decoys: that is the ranking skill needed to place generated
candidates (molecules outside every database) at the top.

    .venv\\Scripts\\python.exe -X utf8 experiments\\ice_ft_own_20261123\\isomer_bench.py
Output: payload/I_test.parquet + payload/I_sub.csv (candidates shuffled; no labels) and private/I_truth.parquet.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAY = HERE / 'payload'
PRIV = HERE / 'private'
SRC = ROOT / 'experiments' / 'col_signals_20261120' / 'results'
N_E180, N_DECOY, MIN_DECOY = 800, 30, 8
COLS = ['molecule_id', 'spectrum_id', 'adduct', 'instrument_type', 'precursor_mz', 'collision_energy_orig', 'ms2_mzs', 'ms2_normalized_intensities']
SUB = {'O', 'C', 'N', 'F', 'Cl', 'Br'}


def h(s):
    return int(hashlib.blake2b(s.encode(), digest_size=8).hexdigest(), 16)


def key14(m):
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return None


def isomers(smi, cap=400):
    """Same-formula structures obtained by moving one terminal substituent to another atom that carries a hydrogen."""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return []
    m = Chem.RemoveHs(m)
    Chem.Kekulize(m, clearAromaticFlags=True)
    form = CalcMolFormula(m)
    k0 = key14(m)
    out = {}
    subs = [(a.GetIdx(), a.GetNeighbors()[0].GetIdx()) for a in m.GetAtoms()
            if a.GetDegree() == 1 and a.GetSymbol() in SUB and not a.IsInRing() and a.GetFormalCharge() == 0
            and m.GetBondBetweenAtoms(a.GetIdx(), a.GetNeighbors()[0].GetIdx()).GetBondType() == Chem.BondType.SINGLE]
    targets = [a.GetIdx() for a in m.GetAtoms() if a.GetTotalNumHs() >= 1 and a.GetSymbol() in ('C', 'O', 'N') and a.GetFormalCharge() == 0]
    for s, a in subs:
        ssym = m.GetAtomWithIdx(s).GetSymbol()
        for t in targets:
            if t in (s, a):
                continue
            tsym = m.GetAtomWithIdx(t).GetSymbol()
            if ssym != 'C' and tsym != 'C':          # O-O, N-O, halogen-heteroatom bonds are not natural-product chemistry
                continue
            rw = Chem.RWMol(m)
            rw.RemoveBond(s, a)
            rw.AddBond(s, t, Chem.BondType.SINGLE)
            for i in (a, t):
                rw.GetAtomWithIdx(i).SetNumExplicitHs(0)
                rw.GetAtomWithIdx(i).SetNoImplicit(False)
            try:
                p = rw.GetMol()
                Chem.SanitizeMol(p)
                if CalcMolFormula(p) != form:
                    continue
                k = key14(p)
                if k is None or k == k0 or k in out:
                    continue
                out[k] = Chem.MolToSmiles(p)
            except Exception:
                continue
            if len(out) >= cap:
                return list(out.items())
    return list(out.items())


def main():
    PAY.mkdir(exist_ok=True)
    PRIV.mkdir(exist_ok=True)
    sm = pd.read_parquet(SRC / 'struct_meta.parquet', columns=['inchikey14', 'normalized_smiles', 'in_enveda180', 'in_np_examples'])
    hold = {x.strip() for x in open(PAY / 'holdout_ik14.txt') if x.strip()}
    sm = sm[sm.inchikey14.isin(hold)].drop_duplicates('inchikey14')
    npx = sm[sm.in_np_examples]
    e = sm[sm.in_enveda180 & ~sm.in_np_examples]
    e = e.assign(hh=e.inchikey14.map(h)).sort_values('hh').head(N_E180 * 2)       # twice as many: some have too few isomers
    rng = np.random.default_rng(20261123)
    rows, stats = [], dict(np_in=len(npx), e180_in=len(e))
    for group, d, limit in (('np', npx, 10 ** 9), ('e180', e, N_E180)):
        kept = 0
        for k, smi in zip(d.inchikey14, d.normalized_smiles):
            if kept >= limit:
                break
            iso = isomers(smi)
            if len(iso) < MIN_DECOY:
                continue
            pick = [iso[i] for i in rng.permutation(len(iso))[:N_DECOY]]
            cands = [(k, smi, True)] + [(kk, ss, False) for kk, ss in pick]
            order = rng.permutation(len(cands))
            mid = f'I{len(rows):05d}'
            rows.append(dict(molecule_id=mid, group=group, ik14=k, n_isomers_total=len(iso), cands=[cands[i] for i in order]))
            kept += 1
        stats[f'{group}_kept'] = kept
    mid_of = {r['ik14']: r['molecule_id'] for r in rows}
    pf = pq.ParquetFile(ROOT / 'data' / 'train.parquet')
    need = ['ingest_lib', 'inchikey14', 'adduct', 'instrument_type', 'precursor_mz', 'collision_energy_orig', 'ms2_mzs', 'ms2_normalized_intensities']
    parts = []
    for g in range(pf.metadata.num_row_groups):
        head = pf.read_row_group(g, columns=['ingest_lib', 'inchikey14']).to_pandas()
        m = head.inchikey14.isin(mid_of).values & head.ingest_lib.isin(['enveda-180', 'enveda-np-examples']).values
        if m.any():
            parts.append(pf.read_row_group(g, columns=need).to_pandas()[m])
    sp = pd.concat(parts, ignore_index=True)
    sp['molecule_id'] = sp.inchikey14.map(mid_of)
    sp = sp.sort_values('molecule_id').reset_index(drop=True)
    sp['spectrum_id'] = [f'{m}_s{i:03d}' for m, i in zip(sp.molecule_id, sp.groupby('molecule_id').cumcount())]
    have = set(sp.molecule_id)
    rows = [r for r in rows if r['molecule_id'] in have]
    pq.write_table(pa.Table.from_pandas(sp[COLS], preserve_index=False), PAY / 'I_test.parquet', compression='zstd')
    pd.DataFrame({'molecule_id': [r['molecule_id'] for r in rows], 'smiles': [';'.join(c[1] for c in r['cands']) for r in rows]}).to_csv(PAY / 'I_sub.csv', index=False)
    truth = pd.DataFrame([dict(molecule_id=r['molecule_id'], group=r['group'], ik14=r['ik14'], pos=int([c[2] for c in r['cands']].index(True)),
                               n=len(r['cands']), n_isomers_total=r['n_isomers_total']) for r in rows])
    truth.to_parquet(PRIV / 'I_truth.parquet', index=False)
    stats.update(molecules=len(rows), spectra=int(len(sp)), by_group=truth.group.value_counts().to_dict(), candidates_median=float(truth.n.median()),
                 isomers_total_median=float(truth.n_isomers_total.median()), chance_top1=float((1 / truth.n).mean()),
                 adducts=sp.adduct.value_counts().head(6).to_dict(), bytes_test=(PAY / 'I_test.parquet').stat().st_size)
    (PAY / 'I_bench.json').write_text(json.dumps(stats, indent=1), encoding='utf-8')
    print(json.dumps(stats, indent=1))
    ex = rows[0]
    print('example truth:', [c[1] for c in ex['cands'] if c[2]][0], '| decoys:', [c[1] for c in ex['cands'] if not c[2]][:3])


if __name__ == '__main__':
    main()
