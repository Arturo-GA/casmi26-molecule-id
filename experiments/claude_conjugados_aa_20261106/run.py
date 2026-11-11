"""CLAUDE-CONJ-AA: amino-acid amide conjugation of spectral analogs from train (see PROTOCOL.txt).

Phase 1 (no labels): for every R10 query, find acid parents in train whose mass differs from the query's
neutral mass by an amino-acid residue (addition) or by a residue swap (strip terminal amino acid, add
another), score parents by spectral similarity, build amide products within 10 ppm, save products+hash.
Phase 2 (labels): evaluate. CPU one thread.
"""
import os
for n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[n] = '1'
import sys, json, time, hashlib, collections
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as D

RDLogger.DisableLog('rdApp.*')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IDX = ROOT / 'experiments/claude_ciego_clase3_20261106/tools/analog_index'
R10 = ROOT / 'experiments/r10_r8_confirmation_0479_gpu'
sys.path.insert(0, str(R10 / 'upload'))
from metric_key import metric_key  # noqa: E402

OUT = HERE / 'results'; OUT.mkdir(exist_ok=True)
t0 = time.time()
H, O, E = 1.00782503223, 15.99491461957, 0.000548579909065
H2O = 2 * H + O
ADD = {'[M+H]+': H - E, '[M+NH4]+': 14.00307400443 + 4 * H - E, '[M+Na]+': 22.989769282 - E,
       '[M-H]-': -(H - E), '[M+K]+': 38.9637064864 - E}
AA = {'Gly': 'NCC(=O)O', 'Ala': 'NC(C)C(=O)O', 'Ser': 'NC(CO)C(=O)O', 'Pro': 'N1CCCC1C(=O)O', 'Val': 'NC(C(C)C)C(=O)O',
      'Thr': 'NC(C(C)O)C(=O)O', 'Cys': 'NC(CS)C(=O)O', 'Leu': 'NC(CC(C)C)C(=O)O', 'Ile': 'NC(C(C)CC)C(=O)O',
      'Asn': 'NC(CC(N)=O)C(=O)O', 'Asp': 'NC(CC(=O)O)C(=O)O', 'Gln': 'NC(CCC(N)=O)C(=O)O', 'Lys': 'NC(CCCCN)C(=O)O',
      'Glu': 'NC(CCC(=O)O)C(=O)O', 'Met': 'NC(CCSC)C(=O)O', 'His': 'NC(Cc1c[nH]cn1)C(=O)O', 'Phe': 'NC(Cc1ccccc1)C(=O)O',
      'Arg': 'NC(CCCNC(N)=N)C(=O)O', 'Tyr': 'NC(Cc1ccc(O)cc1)C(=O)O', 'Trp': 'NC(Cc1c[nH]c2ccccc12)C(=O)O',
      'Tau': 'NCCS(=O)(=O)O', 'bAla': 'NCCC(=O)O', 'GABA': 'NCCCC(=O)O', 'Orn': 'NC(CCCN)C(=O)O',
      'Cit': 'NC(CCCNC(N)=O)C(=O)O'}
AAM = {k: Chem.MolFromSmiles(v) for k, v in AA.items()}
RES = {k: D.CalcExactMolWt(m) - H2O for k, m in AAM.items()}
COOH = Chem.MolFromSmarts('[CX3](=O)[OX2H1]')
STRIP = [Chem.MolFromSmarts(s) for s in ('[CX3:1](=O)[NX3H1][CX4][CX3](=O)[OX2H1]', '[CX3:1](=O)[NX3H1]CCS(=O)(=O)[OX2H1]',
                                         '[CX3:1](=O)[NX3H1]CC[CX3](=O)[OX2H1]', '[CX3:1](=O)[NX3H1]CCC[CX3](=O)[OX2H1]')]


def strip_terminal(m):
    """Free acids obtained by cutting a terminal amino-acid amide (C(=O)-N bond), one per match."""
    outs = []
    for patt in STRIP:
        for match in m.GetSubstructMatches(patt):
            c_idx, n_idx = match[0], match[2]
            rw = Chem.RWMol(m)
            rw.RemoveBond(c_idx, n_idx)
            oh = rw.AddAtom(Chem.Atom(8))
            rw.AddBond(c_idx, oh, Chem.BondType.SINGLE)
            try:
                mol2 = rw.GetMol()
                Chem.SanitizeMol(mol2)
                groups = Chem.GetMolFrags(mol2, asMols=False)
                core = next(gr for gr in groups if c_idx in gr)
                f = Chem.RWMol(mol2)
                for ai in sorted(set(range(mol2.GetNumAtoms())) - set(core), reverse=True):
                    f.RemoveAtom(ai)
                f = f.GetMol(); Chem.SanitizeMol(f)
            except Exception:
                continue
            if f.GetNumHeavyAtoms() >= 8:
                s = Chem.MolToSmiles(f)
                if s not in outs:
                    outs.append(s)
    return outs


def amidate(acid, aa):
    """All products of acid (any free COOH) + amino acid alpha/terminal amine (atom 0)."""
    am = AAM[aa]
    prods = []
    for match in acid.GetSubstructMatches(COOH):
        c, oh = match[0], match[2]
        combo = Chem.RWMol(Chem.CombineMols(acid, am))
        n_idx = acid.GetNumAtoms()  # atom 0 of the amino acid
        combo.AddBond(c, n_idx, Chem.BondType.SINGLE)
        combo.RemoveAtom(oh)
        try:
            p = combo.GetMol(); Chem.SanitizeMol(p)
            prods.append(Chem.MolToSmiles(p))
        except Exception:
            pass
    return prods


# ---------------- parents from train
ids = pd.read_parquet(IDX / 'identities.parquet')
acid_rows = []  # (ident, acid_smiles, acid_mass, kind)
for i, s in enumerate(ids.smiles):
    if not isinstance(s, str) or 'O' not in s:
        continue
    m = Chem.MolFromSmiles(s)
    if m is None or not m.HasSubstructMatch(COOH):
        continue
    acid_rows.append((i, s, D.CalcExactMolWt(m), 'libre'))
    for a in strip_terminal(m):
        am = Chem.MolFromSmiles(a)
        if am is not None:
            acid_rows.append((i, a, D.CalcExactMolWt(am), 'sin_aminoacido_terminal'))
acids = pd.DataFrame(acid_rows, columns=['ident', 'smiles', 'mass', 'kind']).sort_values('mass').reset_index(drop=True)
print('padres acido', len(acids), 'de', acids.ident.nunique(), 'identidades', round(time.time() - t0), 's', flush=True)
amass = acids.mass.to_numpy()

# ---------------- index for spectral similarity
X = {n: np.load(IDX / f'{n}.npy', mmap_mode='r') for n in ('prec', 'mode', 'ident', 'mz', 'w')}
ident_arr = np.asarray(X['ident'])
order = np.argsort(ident_arr, kind='stable')
starts = np.searchsorted(ident_arr[order], np.arange(len(ids) + 1))


def rows_of(i):
    return order[starts[i]:starts[i + 1]]


def cosine(qspecs, rows):
    if len(rows) == 0:
        return 0.0, 0
    cm = np.asarray(X['mz'][rows], np.float32); cw = np.asarray(X['w'][rows], np.float32)
    prec = np.asarray(X['prec'][rows], np.float32); mode = np.asarray(X['mode'][rows])
    best, bestn = 0.0, 0
    for qm, qw, qp, qmode in qspecs:
        ok = mode == qmode
        if not ok.any():
            continue
        dp = (qp - prec[ok])[:, None, None]
        c = cm[ok][:, None, :]
        match = ((np.abs(c - qm[None, :, None]) <= 0.01) | (np.abs(c + dp - qm[None, :, None]) <= 0.01)) & (c > 0)
        prod = np.where(match, cw[ok][:, None, :] * qw[None, :, None], 0)
        sc = prod.max(axis=2).sum(axis=1); nm = match.any(axis=2).sum(axis=1)
        j = int(np.argmax(sc))
        if sc[j] > best:
            best, bestn = float(sc[j]), int(nm[j])
    return best, bestn


q = pd.read_parquet(R10 / 'upload/queries.parquet')
products, stats = {}, {}
lo_res, hi_res = min(RES.values()), max(RES.values())
for k, (mid, g) in enumerate(q.groupby('molecule_id')):
    ms, qspecs = [], []
    for r in g.itertuples():
        if r.adduct in ADD:
            ms.append(r.precursor_mz - ADD[r.adduct])
        mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
        keep = (mz < r.precursor_mz - 0.5) & (it >= 0.01)
        mz, it = mz[keep], it[keep]
        o = np.argsort(-it)[:16]
        if len(o):
            w = np.sqrt(it[o]); w = w / np.linalg.norm(w)
            qspecs.append((mz[o].astype(np.float32), w.astype(np.float32), np.float32(r.precursor_mz), 1 if r.ionization_mode == 'positive' else -1))
    if not ms:
        continue
    M = float(np.mean(ms)); tol = M * 10e-6
    cand = {}  # (acid_row, aa) -> product list
    for aa, rm in RES.items():
        target = M - rm
        a0, a1 = np.searchsorted(amass, target - tol), np.searchsorted(amass, target + tol, side='right')
        for j in range(a0, a1):
            cand.setdefault(j, []).append(aa)
    par = []
    for j, aas in cand.items():
        i = int(acids.ident[j])
        cs, nm = cosine(qspecs, rows_of(i))
        par.append((cs, nm, j, aas))
    par.sort(key=lambda x: -x[0])
    out = collections.OrderedDict()
    gated = [p for p in par if p[0] >= 0.3 and p[1] >= 3][:10]
    for tag, plist in (('gated', gated), ('mass_only', par[:60])):
        for cs, nm, j, aas in plist:
            acid = Chem.MolFromSmiles(acids.smiles[j])
            for aa in aas:
                for ps in amidate(acid, aa):
                    pm = Chem.MolFromSmiles(ps)
                    if pm is None or abs(D.CalcExactMolWt(pm) - M) > tol:
                        continue
                    key = metric_key(ps)
                    if key and key not in out:
                        out[key] = dict(smiles=ps, cos=round(cs, 3), aa=aa, kind=acids.kind[j], tag=tag)
    products[mid] = list(out.items())
    stats[mid] = dict(M=M, parents_mass=len(par), parents_gated=len(gated))
    if k % 50 == 0:
        print(k, mid[:12], 'padres', len(par), 'gated', len(gated), 'productos', len(out), round(time.time() - t0), 's', flush=True)

pf = OUT / 'products.json'
pf.write_text(json.dumps(dict(products=products, stats=stats)), encoding='utf-8')
sha = hashlib.sha256(pf.read_bytes()).hexdigest()
(OUT / 'FREEZE.json').write_text(json.dumps(dict(products_sha256=sha, seconds=round(time.time() - t0, 1)), indent=1))
print('fase 1 congelada', sha[:16], round(time.time() - t0), 's', flush=True)

# ---------------- phase 2: evaluation with labels
lab = {x['molecule_id']: x for x in json.loads((R10 / 'upload/labels.json').read_text(encoding='utf-8'))}
a = pd.read_parquet(ROOT / 'experiments/r53_catalogue_coverage/per_query.parquet')
b = pd.read_parquet(ROOT / 'experiments/r55_pubchem_identity_audit/per_query.parquet')[['molecule_id', 'verified_catalogue']]
d = a.merge(b, on='molecule_id')
STER = Chem.MolFromSmarts('C1CCC2C(C1)CCC1C2CCC2CCCC12')
AMID = Chem.MolFromSmarts('[CX3](=O)[NX3][CX4][CX3](=O)[OX2H1,OX1-,OX2]')
rows = []
for r in d.itertuples():
    L = lab[r.molecule_id]; m = Chem.MolFromSmiles(L['smiles'])
    conj = m.HasSubstructMatch(STER) and m.HasSubstructMatch(AMID)
    any_aa_amide = m.HasSubstructMatch(AMID)
    c3 = (not r.verified_catalogue) and (not r.in_catalogue)
    prods = products.get(r.molecule_id, [])
    keys_g = [kk for kk, v in prods if v['tag'] == 'gated']
    keys_all = [kk for kk, _ in prods]
    rk_g = keys_g.index(L['key']) + 1 if L['key'] in keys_g else 0
    rows.append(dict(molecule_id=r.molecule_id, bottleneck=r.bottleneck, c3=c3, conj_esteroide=conj, conj_aa=any_aa_amide,
                     n_gated=len(keys_g), n_all=len(keys_all), hit_gated=rk_g > 0, rank_gated=rk_g,
                     hit_any=L['key'] in keys_all, base_top1=r.bottleneck == '01_correct_first'))
t = pd.DataFrame(rows)
t.to_csv(OUT / 'per_query.csv', index=False)


def summ(g):
    return dict(n=len(g), con_productos=int((g.n_gated > 0).sum()), mediana_productos=float(g.n_gated[g.n_gated > 0].median()) if (g.n_gated > 0).any() else 0,
                respuesta_en_productos_gated=int(g.hit_gated.sum()), respuesta_en_cualquier=int(g.hit_any.sum()),
                puesto1_gated=int((g.rank_gated == 1).sum()), mrr_gated=float(np.where(g.rank_gated > 0, 1 / np.maximum(g.rank_gated, 1), 0).mean()))


res = dict(tipo_clase3=summ(t[t.c3]), tipo_clase3_conjugado_esteroide=summ(t[t.c3 & t.conj_esteroide]),
           tipo_clase3_otro=summ(t[t.c3 & ~t.conj_esteroide]), conjugados_aa_no_clase3=summ(t[~t.c3 & t.conj_aa]),
           resto=summ(t[~t.c3 & ~t.conj_aa]), base_acierta=summ(t[t.base_top1]), todos=summ(t),
           seconds=round(time.time() - t0, 1), products_sha256=sha)
(OUT / 'summary.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
print(json.dumps(res, indent=1))
