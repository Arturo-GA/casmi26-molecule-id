"""Headroom prep (read-only on project files). Builds per-molecule and per-candidate tables for R10b.
Writes only into this scratch folder."""
import os
for n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[n] = '1'
import collections
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
ROOT = Path(r'C:/Kaggle/CASMI 2026')
sys.path.insert(0, str(ROOT))
from tools.metric_key import metric_key, plain_key  # noqa: E402
sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score'))
import npscorer  # noqa: E402

OUT = Path(__file__).resolve().parent
R = ROOT / 'experiments' / 'r10b_external_np_0501'
O = R / 'outputs' / 'raw0501_runpod_l40s_fp16_empty_pool_v2'
T0 = time.time()
NPM = npscorer.readNPModel()
MFP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def log(*a):
    print(f'[{time.time() - T0:7.1f}s]', *a, flush=True)


# ---------------- SMARTS classes (cheap, heuristic) ----------------
S = {k: Chem.MolFromSmarts(v) for k, v in {
    'pyranose': '[#6;R1]1(-[#8])[#6;R1](-[#8])[#6;R1](-[#8])[#6;R1][#8;R1][#6;R1]1',
    'furanose': '[#6;R1]1(-[#8])[#6;R1](-[#8])[#6;R1][#8;R1][#6;R1]1',
    'flav2': 'c1ccccc1-[#6;R]1~[#6;R]~[#6;R]~c2ccccc2~[#8;R]1',
    'flav3': 'c1ccccc1-[#6;R]1~[#6;R]~[#8;R]~c2ccccc2~[#6;R]1',
    'chalcone': 'c1ccccc1-[CX3](=O)-[#6]~[#6]-c1ccccc1',
    'coumarin': '[#8]=[#6]1~[#6]~[#6]~c2ccccc2~[#8]1',
    'steroid': '[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2',
    'aa_backbone': '[NX3][CX4][CX3](=O)[NX3,OX2]',
    'amide': '[NX3][CX3](=O)[#6]',
    'basic_N': '[NX3;!$(N-[#6]=[O,S,N]);!$(N-[S,P]=O);!$(N-a);!$(N#*);!$(N=*);!$([N]-[N]);!$(N-O)]',
    'arom_n': '[n]',
    'ring_N': '[#7;R]',
    'fatty_chain': '[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]~[CH2,CH1;!R]',
    'cinnamoyl': 'c1ccccc1[CH]=[CH]C(=O)[O,N]',
    'phenol': 'c[OX2H]',
    'methyl_q': '[CH3][CX4;H0,H1]',
    'carboxylic': 'C(=O)[OX2H1]',
    'quinone': '[#6X3]1(=O)[#6X3]=,:[#6X3][#6X3](=O)[#6X3]=,:[#6X3]1',
    'indole': 'c1ccc2[nH]ccc2c1',
    'purine_like': 'c1ncc2nc[nH]c2n1',
    'nucleoside': '[#7;R]-[#6;R1]1[#8;R1][#6;R1][#6;R1][#6;R1]1',
}.items()}


def classify(m):
    """Return (primary class, flags dict). Heuristic, first-match priority."""
    if m is None:
        return 'unparsed', {}
    f = {k: len(m.GetSubstructMatches(p)) for k, p in S.items()}
    atoms = collections.Counter(a.GetSymbol() for a in m.GetAtoms())
    nC, nN, nO = atoms.get('C', 0), atoms.get('N', 0), atoms.get('O', 0)
    hal = sum(atoms.get(x, 0) for x in ('F', 'Cl', 'Br', 'I'))
    sugars = f['pyranose'] + f['furanose']
    arom_rings = rdMolDescriptors.CalcNumAromaticRings(m)
    fsp3 = rdMolDescriptors.CalcFractionCSP3(m)
    flags = dict(sugar=sugars > 0, flavonoid=(f['flav2'] + f['flav3'] + f['chalcone']) > 0, coumarin=f['coumarin'] > 0,
                 steroid=f['steroid'] > 0, peptide=f['aa_backbone'] >= 2, fatty=f['fatty_chain'] > 0,
                 alkaloid=(nN > 0 and (f['basic_N'] > 0 or f['arom_n'] > 0) and f['ring_N'] > 0 and f['aa_backbone'] < 2),
                 terpenoid=(nN == 0 and hal == 0 and nC >= 10 and fsp3 >= 0.5 and arom_rings <= 1 and f['methyl_q'] >= 2 and f['fatty_chain'] == 0),
                 halogen=hal > 0, phenylpropanoid=f['cinnamoyl'] > 0, polyphenol=f['phenol'] >= 2, nucleoside=f['nucleoside'] > 0)
    if flags['peptide']:
        c = 'peptide'
    elif flags['nucleoside']:
        c = 'nucleoside'
    elif flags['flavonoid']:
        c = 'flavonoid'
    elif flags['steroid']:
        c = 'steroid'
    elif flags['coumarin']:
        c = 'coumarin'
    elif flags['alkaloid']:
        c = 'N-heterocycle/alkaloid'
    elif flags['terpenoid']:
        c = 'terpenoid-like'
    elif flags['fatty']:
        c = 'fatty/lipid'
    elif flags['phenylpropanoid'] or flags['polyphenol']:
        c = 'phenylpropanoid/polyphenol'
    elif nN > 0:
        c = 'other N'
    else:
        c = 'other CHO(S)'
    if flags['sugar'] and c not in ('nucleoside',):
        flags['glycoside'] = True
    else:
        flags['glycoside'] = False
    return c, flags


def formula(m):
    try:
        return rdMolDescriptors.CalcMolFormula(m)
    except Exception:
        return None


def parse_formula(fs):
    d = collections.Counter()
    if not fs:
        return d
    fs = re.sub(r'[+-]\d*$', '', fs)
    for el, n in re.findall(r'([A-Z][a-z]?)(\d*)', fs):
        d[el] += int(n) if n else 1
    return d


def fdelta(a, b):
    """formula(a) - formula(b) as a compact string."""
    da, db = parse_formula(a), parse_formula(b)
    keys = sorted(set(da) | set(db), key=lambda e: (e != 'C', e != 'H', e))
    parts = []
    for k in keys:
        v = da.get(k, 0) - db.get(k, 0)
        if v:
            parts.append(f'{k}{v:+d}')
    return ' '.join(parts) if parts else '0'


# ---------------- load ----------------
lab = pd.DataFrame(json.load(open(R / 'panel' / 'labels' / 'all_labels.json', encoding='utf-8')))
lab['usi_lib'] = [';'.join(sorted({(r.get('usi') or '').split(':')[2] if (r.get('usi') or '').count(':') >= 2 else 'NA' for r in recs})) for recs in lab.records]
lab['record_ids'] = [[r.get('record_id') for r in recs] for recs in lab.records]
log('labels', lab.shape)

tests = pd.concat([pd.read_parquet(R / 'panel' / 'batches' / f'batch_00{i}' / 'test.parquet') for i in range(4)], ignore_index=True)
tests['n_peaks'] = tests.ms2_mzs.map(len)
g = tests.groupby('molecule_id')
spec = pd.DataFrame({
    'n_spectra': g.size(),
    'adducts': g.adduct.agg(lambda x: ';'.join(sorted(set(x)))),
    'modes': g.ionization_mode.agg(lambda x: ';'.join(sorted(set(x)))),
    'instruments': g.instrument_type.agg(lambda x: ';'.join(sorted(set(x)))),
    'median_peaks': g.n_peaks.median(),
    'precursor_mz': g.precursor_mz.min(),
})
log('spectra', tests.shape, spec.shape)

ev = pd.read_parquet(O / 'final_candidate_evidence.parquet')
key_of = {(m, s): k for m, s, k in zip(ev.molecule_id, ev.smiles, ev.metric_key)}
libmax = ev.groupby('molecule_id').library_max.max()

versions = ['submission_pre_n035net.csv', 'submission_pre_apex_extlib.csv', 'submission_pre_aprior.csv', 'submission_pre_npx.csv', 'submission_pre_e180x.csv', 'submission.csv']
lists = {}
for v in versions:
    s = pd.read_csv(O / v, dtype=str, keep_default_na=False)
    lists[v] = {m: [x for x in t.split(';') if x] for m, t in zip(s.molecule_id, s.smiles)}

# metric keys for SMILES absent from final evidence
mk_cache = {}
extra = set()
for v in versions:
    for m, c in lists[v].items():
        for s_ in c:
            if (m, s_) not in key_of:
                extra.add(s_)
log('extra smiles needing metric keys', len(extra))
for i, s_ in enumerate(sorted(extra)):
    mk_cache[s_] = metric_key(s_)
    if i % 1000 == 0:
        log('  mk', i)


def key(m, s_):
    k = key_of.get((m, s_))
    if k is None:
        k = mk_cache.get(s_)
        if k is None and s_ not in mk_cache:
            k = metric_key(s_)
            mk_cache[s_] = k
    return k


truth = dict(zip(lab.molecule_id, lab.key))
ranks = {}
for v in versions:
    rr = {}
    for m in lab.molecule_id:
        c = lists[v].get(m, [])
        pos = None
        for i, s_ in enumerate(c[:25]):
            if key(m, s_) == truth[m]:
                pos = i + 1
                break
        rr[m] = pos
    ranks[v] = rr
    log(v, 'MRR', np.mean([0 if rr[m] is None else 1 / rr[m] for m in lab.molecule_id]))

# ---------------- extlib membership ----------------
cands_cache = pd.read_parquet(R / 'cache' / 'candidates.parquet', columns=['key', 'in_public_extlib_snapshot'])
ext_new = dict(zip(cands_cache.key, cands_cache.in_public_extlib_snapshot))
ext = pd.read_parquet(ROOT / 'research' / 'external' / 'extlib_gnps_full' / 'ext_meta.parquet', columns=['inchikey14', 'normalized_smiles', 'source_id', 'instrument_type', 'source_library'])
ext_ids = set(ext.source_id.astype(str))
ext_ik = set(ext.inchikey14.astype(str))


def heavy_sig(m):
    return tuple(sorted(collections.Counter(a.GetAtomicNum() for a in m.GetAtoms() if a.GetAtomicNum() != 1).items()))


need = collections.defaultdict(set)
tm = {}
for m_, s_, k_ in zip(lab.molecule_id, lab.smiles, lab.key):
    mol = Chem.MolFromSmiles(s_)
    tm[m_] = mol
    need[heavy_sig(mol)].add(k_)
found = set()
for s_ in sorted(set(ext.normalized_smiles.dropna())):
    mol = Chem.MolFromSmiles(s_)
    if mol is None:
        continue
    sig = heavy_sig(mol)
    if sig not in need:
        continue
    k_ = metric_key(s_)
    if k_ in need[sig]:
        found.add(k_)
log('extlib structure matches (metric key, all 1312 truths)', len(found))

# ---------------- pool / lotus ----------------
pool = pd.read_csv(ROOT / 'research' / 'external' / 'pubchem_popularity_prior' / 'pool_popularity.csv',
                   usecols=['inchikey14', 'formula', 'pop', 'np_coconut', 'np_lotus', 'np_npatlas', 'src_mask'])
pool_np = pool.assign(np=(pool.np_coconut + pool.np_lotus + pool.np_npatlas) > 0).groupby('inchikey14').agg(np=('np', 'max'), pop=('pop', 'max'), coconut=('np_coconut', 'max'), lotus=('np_lotus', 'max'), npatlas=('np_npatlas', 'max'), src=('src_mask', lambda x: int(np.bitwise_or.reduce(x.astype(int).values))))
pool_np = pool_np.to_dict('index')
lotus = set(pd.read_parquet(ROOT / 'research' / 'external' / 'np_knowledge_table' / 'lotus_structure_genus.parquet', columns=['ik14']).ik14)
log('pool keys', len(pool_np), 'lotus keys', len(lotus))

# ---------------- per-molecule + per-candidate ----------------
rows, crow = [], []
final = lists['submission.csv']
for r in lab.itertuples(index=False):
    m = r.molecule_id
    tmol = tm[m]
    tfp = MFP.GetFingerprint(tmol)
    tform = formula(tmol)
    c = final.get(m, [])
    cmols = [Chem.MolFromSmiles(s_) for s_ in c]
    cforms = [formula(x) if x is not None else None for x in cmols]
    cfps = [MFP.GetFingerprint(x) if x is not None else None for x in cmols]
    tan = [DataStructs.TanimotoSimilarity(tfp, f) if f is not None else np.nan for f in cfps]
    ckeys = [key(m, s_) for s_ in c]
    cpk = [plain_key(s_) for s_ in c]
    for i, s_ in enumerate(c):
        crow.append(dict(molecule_id=m, pos=i + 1, smiles=s_, metric_key=ckeys[i], plain_key=cpk[i], formula=cforms[i],
                         heavy=cmols[i].GetNumHeavyAtoms() if cmols[i] is not None else np.nan, tan_truth=tan[i], is_truth=ckeys[i] == r.key))
    rank = ranks['submission.csv'][m]
    lead_form = cforms[0] if cforms else None
    same_form_pos = [i + 1 for i, f in enumerate(cforms) if f == tform]
    nontruth_tan = [t for i, t in enumerate(tan) if ckeys[i] != r.key and not np.isnan(t)]
    best_i = int(np.nanargmax([t if ckeys[i] != r.key else -1 for i, t in enumerate(tan)])) if c else None
    cls, flags = classify(tmol)
    lcls, _ = classify(cmols[0]) if cmols and cmols[0] is not None else ('none', {})
    try:
        nps = npscorer.scoreMol(tmol, NPM)
    except Exception:
        nps = np.nan
    stereo = len(Chem.FindMolChiralCenters(Chem.MolFromSmiles(r.smiles), includeUnassigned=True, useLegacyImplementation=False))
    pk_ = r.plain_key
    pinfo = pool_np.get(r.key) or pool_np.get(pk_)
    in_ext_struct = (r.key in found) or (pk_ in ext_ik)
    exact_spec = any(str(x) in ext_ids for x in r.record_ids)
    rows.append(dict(
        molecule_id=m, cohort=r.cohort, split=r.split, np_status=r.np_status, key=r.key, plain_key=pk_, smiles=r.smiles,
        formula=tform, label_formula=r.formula, mass=r.mass, pop=r.pop, pop_bin=r.pop_bin, spectral_flag=r.spectral_flag,
        annotation_table=r.annotation_table if isinstance(r.annotation_table, str) else 'none', usi_lib=r.usi_lib,
        rank=rank, rr=0.0 if rank is None else 1.0 / rank,
        rank_pre_n035net=ranks['submission_pre_n035net.csv'][m], rank_pre_apex=ranks['submission_pre_apex_extlib.csv'][m],
        rank_pre_aprior=ranks['submission_pre_aprior.csv'][m], rank_pre_npx=ranks['submission_pre_npx.csv'][m], rank_pre_e180x=ranks['submission_pre_e180x.csv'][m],
        n_cands=len(c), library_max=float(libmax.get(m, 0.0)),
        leader_smiles=c[0] if c else None, leader_formula=lead_form, leader_formula_ok=(lead_form == tform),
        leader_changed_by_apex=(lists['submission_pre_apex_extlib.csv'].get(m, [None])[0] != (c[0] if c else None)),
        n_list_formulas=len(set(f for f in cforms if f)), true_formula_in_list=bool(same_form_pos), first_true_formula_pos=same_form_pos[0] if same_form_pos else None,
        n_true_formula_in_list=len(same_form_pos),
        tan_leader=tan[0] if tan else np.nan, max_tan_nontruth=max(nontruth_tan) if nontruth_tan else np.nan,
        best_analog_pos=(best_i + 1) if best_i is not None else None,
        best_analog_fdelta=fdelta(tform, cforms[best_i]) if best_i is not None and cforms[best_i] else None,
        leader_fdelta=fdelta(tform, lead_form) if lead_form else None,
        heavy=tmol.GetNumHeavyAtoms(), mw=Descriptors.MolWt(tmol), rings=rdMolDescriptors.CalcNumRings(tmol),
        arom_rings=rdMolDescriptors.CalcNumAromaticRings(tmol), fsp3=rdMolDescriptors.CalcFractionCSP3(tmol),
        nN=sum(a.GetSymbol() == 'N' for a in tmol.GetAtoms()), nO=sum(a.GetSymbol() == 'O' for a in tmol.GetAtoms()),
        halogen=bool(flags.get('halogen')), stereocenters=stereo, np_score=nps, chem_class=cls, glycoside=bool(flags.get('glycoside')),
        leader_class=lcls,
        in_pool=pinfo is not None, pool_np=bool(pinfo and pinfo['np']), pool_coconut=bool(pinfo and pinfo['coconut']), pool_lotus=bool(pinfo and pinfo['lotus']),
        in_lotus_table=(r.key in lotus) or (pk_ in lotus),
        extlib_struct=bool(in_ext_struct), extlib_struct_codex=ext_new.get(r.key) if r.cohort == 'new' else None, extlib_exact_spectrum=bool(exact_spec),
    ))
    if len(rows) % 200 == 0:
        log('mols', len(rows))

M = pd.DataFrame(rows).merge(spec, left_on='molecule_id', right_index=True, how='left')
C = pd.DataFrame(crow)
M.to_parquet(OUT / 'mols.parquet', index=False)
C.to_parquet(OUT / 'cands.parquet', index=False)
log('saved', M.shape, C.shape)
print('MRR final', M.rr.mean(), 'top1', (M['rank'] == 1).sum(), 'present', M['rank'].notna().sum())
print('extlib struct (all):', M.extlib_struct.value_counts().to_dict(), '| exact spectrum in extlib:', M.extlib_exact_spectrum.value_counts().to_dict())
print('codex extlib vs mine (new):', pd.crosstab(M.loc[M.cohort == 'new', 'extlib_struct'], M.loc[M.cohort == 'new', 'extlib_struct_codex'].astype(str)))
