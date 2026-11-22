"""EPRIOR: acquisition-profile prior for ranked candidate lists.

A molecule measured in the enveda timsTOF campaign leaves more than its fragments: how much of the precursor
survives at 20, 40 and 60 eV and how the ion yield changes between them (ENERGY), how spread its spectra are
(SHAPE), how strongly it ionises in each mode (ABS, from base_peak_intensity; RATIO between adducts) and which
adducts it forms at all (PATTERN). A forward model structure -> observables, trained on the enveda-180 library,
gives every candidate structure a likelihood of the observed profile. Self-contained (numpy, pandas, torch,
rdkit): the same file is embedded in the Kaggle notebook.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

A7 = {'[M+H]+': 'MH', '[M-H]-': 'MmH', '[M+CH2O2-H]-': 'FA', '[M+Na]+': 'Na', '[M+NH4]+': 'NH4',
      '[M+K]+': 'K', '[M+Cl]-': 'Cl'}
EPS = 1e-4
ZCLIP = 6.0
GROUPS = {
    'PATTERN': ['has_MmH', 'has_FA', 'has_Na', 'has_NH4', 'has_K', 'has_Cl', 'has_MH'],
    'ABS_MH': ['tic_MH_20', 'tic_MH_40', 'tic_MH_60', 'tic_MH_st'],
    'ABS_MmH': ['tic_MmH_20', 'tic_MmH_40', 'tic_MmH_60', 'tic_MmH_st'],
    'RATIO': ['d_posneg_40', 'd_posneg_st', 'd_MH_Na_st', 'd_MH_Na_40', 'd_MH_FA_40', 'd_MmH_FA_40'],
    'ENERGY': ['lsurv_MH_20', 'lsurv_MH_st', 'lsurv_MH_40', 'dtic_MH_20_40', 'dtic_MH_40_60', 'dtic_MH_st_40',
               'lsurv_MmH_20', 'lsurv_MmH_st', 'lsurv_MmH_40', 'dtic_MmH_20_40', 'dtic_MmH_40_60'],
    'SHAPE': ['ent_MH_20', 'ent_MH_40', 'ent_MH_60', 'depth_MH_20', 'depth_MH_40', 'depth_MH_60', 'nfr_MH_40',
              'nfr_MH_60', 'ent_MmH_40', 'ent_MmH_60', 'depth_MmH_40', 'depth_MmH_60'],
}
# which energy levels were recorded for an adduct the molecule does show (at 20 eV only ~59 % of the enveda-180
# molecules have an [M+H]+ spectrum): flags are NaN when the adduct itself is absent
GROUPS['CELL'] = [f'cell_{a}_{ce}' for a in ('MH', 'MmH') for ce in ('20', '40', '60', 'st')]
TARGETS = [t for g in GROUPS.values() for t in g]
FLAGS = set(GROUPS['PATTERN'])                  # absent = 0
BINARY = FLAGS | set(GROUPS['CELL'])            # Bernoulli targets
SCORE_GROUPS = ('PATTERN', 'ABS', 'RATIO', 'ENERGY', 'SHAPE', 'CELL')

SMARTS = {
    'cooh': '[CX3](=O)[OX2H1,OX1-]', 'phenol': '[c][OX2H1]', 'alkoh': '[CX4][OX2H1]',
    'amine1': '[NX3;H2;!$(NC=[O,S,N]);!$(N-a);!$(NS=O)]', 'amine2': '[NX3;H1;!$(NC=[O,S,N]);!$(N-a);!$(NS=O)]',
    'amine3': '[NX3;H0;!$(NC=[O,S,N]);!$(N-a);!$(NS=O);!$(N=*)]', 'aniline': '[NX3;!$(NC=[O,S,N]);$(N-a)]',
    'arom_n': '[nX2]', 'arom_nh': '[nX3;H1]', 'amide': '[NX3][CX3](=[OX1])[#6]',
    'urea_carbamate': '[NX3][CX3](=[OX1])[N,O]', 'ester': '[#6][CX3](=O)[OX2H0][#6]', 'ether': '[OD2]([#6])[#6]',
    'ketone': '[#6][CX3](=O)[#6]', 'aldehyde': '[CX3H1](=O)[#6]', 'sulfonamide': '[SX4](=O)(=O)[NX3]',
    'sulfonyl_o': '[SX4](=O)(=O)[OX2H1,OX1-,OX2]', 'nitro': '[NX3+](=O)[O-]', 'nitrile': '[CX2]#[NX1]',
    'quat_n': '[NX4+,nX3+;!$([N+][O-])]', 'guanidine': '[NX3][CX3](=[NX2])[NX3]', 'amidine_imine': '[CX3]=[NX2]',
    'acetal': '[CX4]([OX2])[OX2]', 'thio': '[SX2]', 'imide_acid_nh': '[NX3H1]([CX3]=O)[CX3]=O',
    'tetrazole': 'c1nnn[nH]1', 'halogen': '[F,Cl,Br,I]', 'enol_ketone': '[CX3]=[CX3][OX2H1]', 'phosph': '[PX4](=O)',
    'n_oxide': '[N+,n+][O-]',
}
ELEMS = ['C', 'N', 'O', 'S', 'P', 'F', 'Cl', 'Br', 'I']
DESC = ['MolWt', 'MolLogP', 'TPSA', 'NumHDonors', 'NumHAcceptors', 'NumRotatableBonds', 'RingCount',
        'NumAromaticRings', 'FractionCSP3', 'HeavyAtomCount', 'NumAliphaticRings', 'NumHeteroatoms',
        'MolMR', 'BalabanJ', 'LabuteASA']
N_DESC = len(DESC) + 2 + len(ELEMS) + len(SMARTS)
N_FP = 1024


# ------------------------------------------------------------------------------------------------ spectra
def ce_category(ev, orig=None):
    """'20' | '40' | '60' | 'st' (stepped 20/40/60) | None, from the list of collision energies of a spectrum."""
    vals = None
    if ev is not None:
        try:
            vals = sorted({int(round(abs(float(v)))) for v in ev if v is not None and np.isfinite(float(v))})
        except (TypeError, ValueError):
            vals = None
    if not vals and isinstance(orig, str):
        try:
            vals = sorted({int(round(abs(float(x)))) for x in orig.replace(';', ',').split(',') if x.strip()})
        except ValueError:
            vals = None
    if vals == [20]:
        return '20'
    if vals == [40]:
        return '40'
    if vals == [60]:
        return '60'
    if vals == [20, 40, 60]:
        return 'st'
    return None


def spectrum_summary(mzs, its, pmz):
    """sum of normalised intensities, precursor intensity, spectral entropy, intensity-weighted m/z, peaks >= 1 %."""
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(its, dtype=np.float64)
    if len(it) == 0:
        return None
    s = it.sum()
    if not s > 0:
        return None
    d = mz - float(pmz)
    tol = max(0.01, float(pmz) * 10e-6)
    p = it / s
    return (s, float((it * (np.abs(d) <= tol)).sum()), float(-(p * np.log(np.clip(p, 1e-300, None))).sum()),
            float((it * mz).sum() / s), float((it >= 0.01 * it.max()).sum()))


def spectra_table(df, key):
    """One row per usable spectrum: key, adduct code, energy category and the per-spectrum quantities."""
    rows = []
    has_orig = 'collision_energy_orig' in df.columns
    for r in df.itertuples(index=False):
        a = A7.get(r.adduct)
        if a is None:
            continue
        sm = spectrum_summary(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        bpi = getattr(r, 'base_peak_intensity', np.nan)
        if sm is None or bpi is None or not np.isfinite(bpi) or bpi <= 0:
            continue
        s, prec, ent, wmz, n1 = sm
        rows.append((getattr(r, key), a, ce_category(getattr(r, 'collision_energy_ev', None), getattr(r, 'collision_energy_orig', None) if has_orig else None),
                     np.log10(bpi * s), np.log10(bpi), np.log10(prec / s + EPS), ent, wmz / float(r.precursor_mz), np.log10(n1)))
    return pd.DataFrame(rows, columns=[key, 'a', 'ce', 'tic', 'bpi', 'lsurv', 'ent', 'depth', 'nfr'])


def observables(tab, key):
    """Per-molecule observables (same definitions as COL-SIGNALS S1) from a spectra_table."""
    pres = pd.crosstab(tab[key], tab['a']).gt(0).astype(np.float32)
    out = pd.DataFrame(index=pres.index)
    for a in A7.values():
        out['has_' + a] = pres[a] if a in pres else 0.0
    sc = tab.dropna(subset=['ce'])
    for var in ('tic', 'lsurv', 'ent', 'depth', 'nfr'):
        if len(sc) == 0:
            break
        p = sc.pivot_table(index=key, columns=['a', 'ce'], values=var, aggfunc='mean')
        for (a, ce) in p.columns:
            if a in ('MH', 'MmH') or (a in ('Na', 'FA', 'NH4') and var in ('tic', 'lsurv')):
                out[f'{var}_{a}_{ce}'] = p[(a, ce)]
    g = lambda c: out[c] if c in out else np.nan  # noqa: E731
    out['d_posneg_40'] = g('tic_MH_40') - g('tic_MmH_40')
    out['d_posneg_st'] = g('tic_MH_st') - g('tic_MmH_st')
    out['d_MH_Na_st'] = g('tic_MH_st') - g('tic_Na_st')
    out['d_MH_Na_40'] = g('tic_MH_40') - g('tic_Na_40')
    out['d_MH_FA_40'] = g('tic_MH_40') - g('tic_FA_40')
    out['d_MmH_FA_40'] = g('tic_MmH_40') - g('tic_FA_40')
    for a in ('MH', 'MmH'):
        out[f'dtic_{a}_20_40'] = g(f'tic_{a}_20') - g(f'tic_{a}_40')
        out[f'dtic_{a}_40_60'] = g(f'tic_{a}_40') - g(f'tic_{a}_60')
        out[f'dtic_{a}_st_40'] = g(f'tic_{a}_st') - g(f'tic_{a}_40')
    for a in ('MH', 'MmH'):
        cells = pd.crosstab(sc[key][sc.a == a], sc['ce'][sc.a == a]).gt(0) if len(sc) else pd.DataFrame()
        for ce in ('20', '40', '60', 'st'):
            flag = (cells[ce] if ce in cells else pd.Series(False, index=cells.index)).reindex(out.index).fillna(False).astype(np.float32)
            out[f'cell_{a}_{ce}'] = flag.where(out['has_' + a] > 0)
    for t in TARGETS:
        if t not in out:
            out[t] = np.nan
    return out[TARGETS].astype(np.float32)


# ------------------------------------------------------------------------------------------------ structures
_PATS = None


def mol_features(mol):
    """(uint8 [1024] Morgan r=2 bits, float32 [56] descriptors and functional-group counts) of an RDKit molecule."""
    global _PATS
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    if _PATS is None:
        _PATS = [Chem.MolFromSmarts(v) for v in SMARTS.values()]
    fp = np.zeros(N_FP, dtype=np.uint8)
    fp[list(rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_FP).GetFingerprint(mol).GetOnBits())] = 1
    d = []
    for name in DESC:
        try:
            v = float(getattr(Descriptors, name)(mol))
        except Exception:  # noqa: BLE001
            v = np.nan
        d.append(v)
    d.append(float(Chem.GetFormalCharge(mol)))
    d.append(float(sum(a.GetTotalNumHs() for a in mol.GetAtoms())))
    cnt = {}
    for a in mol.GetAtoms():
        cnt[a.GetSymbol()] = cnt.get(a.GetSymbol(), 0) + 1
    d += [float(cnt.get(e, 0)) for e in ELEMS]
    d += [float(len(mol.GetSubstructMatches(p))) for p in _PATS]
    return fp, np.array(d, dtype=np.float32)


_TE = None


def normal_mol(smiles):
    """Official metric normal form (stereo removed, RDKit canonical tautomer); the parsed form if that fails."""
    global _TE
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    if _TE is None:
        RDLogger.DisableLog('rdApp.*')
        _TE = rdMolStandardize.TautomerEnumerator()
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return None
    try:
        c = Chem.Mol(m)
        Chem.RemoveStereochemistry(c)
        return _TE.Canonicalize(c)
    except Exception:  # noqa: BLE001
        return m


def smiles_features(smiles, normal=True):
    """(packed fp [128] uint8, desc [56] float32) or None. normal=False skips the tautomer canonicalisation."""
    from rdkit import Chem
    m = normal_mol(smiles) if normal else (Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None)
    if m is None:
        return None
    fp, d = mol_features(m)
    return np.packbits(fp), d


# ------------------------------------------------------------------------------------------------ forward model
def make_net(n_in=N_DESC + N_FP, n_out=len(TARGETS)):
    return torch.nn.Sequential(torch.nn.Linear(n_in, 1024), torch.nn.SiLU(), torch.nn.Dropout(0.25),
                               torch.nn.Linear(1024, 512), torch.nn.SiLU(), torch.nn.Dropout(0.25),
                               torch.nn.Linear(512, n_out))


def design(desc, fp_bits, cfg):
    """model input: descriptors standardised with the training constants (clipped) + fingerprint bits."""
    d = np.clip(np.nan_to_num(np.asarray(desc, np.float32), nan=0.0, posinf=0.0, neginf=0.0), -1e4, 1e4)
    z = np.clip((d - np.asarray(cfg['desc_mu'], np.float32)) / np.asarray(cfg['desc_sd'], np.float32), -6, 6)
    return np.concatenate([z, np.asarray(fp_bits, np.float32)], 1).astype(np.float32)


def save(net, cfg, path):
    path = Path(path)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, path)
    path.with_suffix('.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')


def load(path, device='cpu'):
    path = Path(path)
    cfg = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    net = make_net(N_DESC + N_FP, len(cfg['targets']))
    net.load_state_dict({k: v.float() for k, v in torch.load(path, map_location='cpu', weights_only=True).items()})
    return net.to(device).eval(), cfg


@torch.inference_mode()
def predict(net, x, device='cpu'):
    x = torch.tensor(x, device=device)
    return torch.cat([net(x[i:i + 8192]).float().cpu() for i in range(0, len(x), 8192)]).numpy()


def loglik(obs_row, pred, cfg):
    """obs_row: float [targets] (NaN = not observed); pred: [n_candidates, targets] in the model's standardised
    space (logits for the adduct flags). Returns {group: float64 [n_candidates]} for SCORE_GROUPS."""
    tix = {t: j for j, t in enumerate(cfg['targets'])}
    ym, ys, rs = (np.asarray(cfg[k], np.float64) for k in ('ym', 'ys', 'rs'))
    y = np.asarray(obs_row, np.float64)
    yz = (y - ym) / ys
    n = len(pred)
    out = {g: np.zeros(n) for g in SCORE_GROUPS}
    cols = np.array([tix[t] for t in GROUPS['PATTERN']])
    yb = np.nan_to_num(y[cols], nan=0.0)
    pb = np.clip(1.0 / (1.0 + np.exp(-np.clip(pred[:, cols], -30, 30))), 1e-4, 1 - 1e-4)
    out['PATTERN'] = (np.log(pb) * yb + np.log(1 - pb) * (1 - yb)).sum(1)
    for fam in ('ABS_MH', 'ABS_MmH'):
        cols = np.array([tix[t] for t in GROUPS[fam]])
        m = ~np.isnan(yz[cols])
        if m.any():
            rbar = (yz[cols][m][None, :] - pred[:, cols[m]]).mean(1)
            out['ABS'] += -0.5 * np.clip(rbar / cfg['fam_sd'][fam], -ZCLIP, ZCLIP) ** 2
    for g in ('RATIO', 'ENERGY', 'SHAPE'):
        cols = np.array([tix[t] for t in GROUPS[g]])
        m = ~np.isnan(yz[cols])
        if m.any():
            zr = np.clip((yz[cols][m][None, :] - pred[:, cols[m]]) / rs[cols[m]], -ZCLIP, ZCLIP)
            out[g] = (-0.5 * zr ** 2).sum(1)
    if all(t in tix for t in GROUPS['CELL']):
        cols = np.array([tix[t] for t in GROUPS['CELL']])
        m = ~np.isnan(y[cols])
        if m.any():
            pc = np.clip(1.0 / (1.0 + np.exp(-np.clip(pred[:, cols[m]], -30, 30))), 1e-4, 1 - 1e-4)
            out['CELL'] = (np.log(pc) * y[cols][m] + np.log(1 - pc) * (1 - y[cols][m])).sum(1)
    return out


def rerank(n, lls, gamma, lam, keep1=True):
    """New order (indices into the incoming list of length n): -gamma*ln(rank) + sum lam[g]*lls[g], stable;
    with keep1 the incoming leader stays first."""
    s = -float(gamma) * np.log(np.arange(1, n + 1, dtype=np.float64))
    for g, w in lam.items():
        if w:
            s = s + float(w) * np.asarray(lls[g], np.float64)
    if keep1 and n:
        s[0] = np.inf
    return np.argsort(-s, kind='stable')
