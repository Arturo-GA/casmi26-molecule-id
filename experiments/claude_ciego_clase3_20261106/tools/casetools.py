"""Herramientas del analista ciego. Uso: python -I casetools.py <subcomando> <CASO> [opciones]

Subcomandos (todos leen solo packets/<CASO>.json, el catalogo publico R35, el indice de train y PubChem):
  info        resumen del caso: vistas, aducto, masa neutra, picos principales
  formulas    formulas neutras compatibles con la masa (reglas RDBE, H/C, heteroatomos)
  annotate    asigna subformulas ionicas a los picos dada una formula neutra; perdidas desde el precursor
  losses      diferencias precursor-pico y pico-pico contra un diccionario de perdidas; iones diagnosticos
  catalog     estructuras del catalogo local (train + COCONUT) en la ventana de masa
  pubchem     estructuras de PubChem con una formula (popularidad: patentes, literatura); dedup por clave
  pubchem-mass  formulas presentes en PubChem en la ventana de masa (muestra)
  score       puntua SMILES: masa/ppm, formula, clave, puntuacion de fragmentacion (<=2 cortes)
  analogs     busqueda de espectros analogos en train (coseno modificado aproximado)
  similar     PubChem por similitud 2D a un SMILES
  substructure  PubChem por subestructura (SMILES o SMARTS), filtrable por formula
  key         clave de la metrica (InChIKey14 sin estereo, tautomero canonico)
Escribe resultados intermedios en work/<CASO>/ si se pide --out.
"""
import os
for _n in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[_n] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys, json, re, argparse, itertools, collections
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
sys.path.insert(0, str(HERE))
import pubchem as pc  # noqa: E402

M = {'C': 12.0, 'H': 1.00782503223, 'N': 14.00307400443, 'O': 15.99491461957, 'P': 30.97376199842,
     'S': 31.9720711744, 'F': 18.99840316273, 'Cl': 34.968852682, 'Br': 78.9183376, 'I': 126.9044719,
     'Si': 27.97692653465, 'B': 11.00930536, 'Se': 79.9165218, 'Na': 22.989769282, 'K': 38.9637064864}
E = 0.000548579909065
VAL = {'C': 4, 'H': 1, 'N': 3, 'O': 2, 'P': 3, 'S': 2, 'F': 1, 'Cl': 1, 'Br': 1, 'I': 1, 'Si': 4, 'B': 3, 'Se': 2}
# adducto -> (composicion anadida a M como dict, carga)
ADD = {'[M+H]+': ({'H': 1}, 1), '[M+NH4]+': ({'N': 1, 'H': 4}, 1), '[M+Na]+': ({'Na': 1}, 1), '[M+K]+': ({'K': 1}, 1),
       '[M-H2O+H]+': ({'H': -1, 'O': -1}, 1), '[M-2H2O+H]+': ({'H': -3, 'O': -2}, 1), '[M-H]-': ({'H': -1}, -1),
       '[M-H2O-H]-': ({'H': -3, 'O': -1}, -1), '[M+CH2O2-H]-': ({'C': 1, 'H': 1, 'O': 2}, -1), '[M+Cl]-': ({'Cl': 1}, -1)}
FT = re.compile(r'([A-Z][a-z]?)(\d*)')


def parse_f(f):
    c = collections.Counter()
    for el, n in FT.findall(f):
        c[el] += int(n) if n else 1
    return dict(c)


def fstr(c):
    order = ['C', 'H'] + sorted(k for k in c if k not in ('C', 'H'))
    return ''.join(f'{e}{c[e] if c[e] != 1 else ""}' for e in order if c.get(e, 0) > 0)


def fmass(c):
    return sum(M[e] * n for e, n in c.items())


def add_shift(adduct):
    comp, z = ADD[adduct]
    return fmass(comp) - z * E, z


def load(case):
    p = EXP / 'packets' / f'{case}.json'
    return json.loads(p.read_text(encoding='utf-8'))


def neutral_masses(pk):
    out = []
    for s in pk['spectra']:
        if s['adduct'] not in ADD:
            continue
        sh, z = add_shift(s['adduct'])
        out.append(s['precursor_mz'] - sh)
    return out


def rdbe(c):
    return 1 + c.get('C', 0) + c.get('Si', 0) - (c.get('H', 0) + sum(c.get(x, 0) for x in ('F', 'Cl', 'Br', 'I'))) / 2 \
        + (c.get('N', 0) + c.get('P', 0) + c.get('B', 0)) / 2


def frag_specs(pk):
    out = []
    for s in pk['spectra']:
        a = np.array(s['peaks'], float)
        if len(a) == 0:
            continue
        keep = (a[:, 1] >= 0.01) & (a[:, 0] < s['precursor_mz'] - 1)
        out.append(dict(mz=a[keep, 0], it=a[keep, 1], adduct=s['adduct'], prec=s['precursor_mz'],
                        mode=1 if s['ionization_mode'] == 'positive' else -1))
    return out


def cmd_info(a):
    pk = load(a.case)
    ms = neutral_masses(pk)
    print(f"caso {pk['case_id']}: {pk['n_spectra']} espectros. {pk.get('note', '')}")
    for s, m in zip(pk['spectra'], ms):
        pe = np.array(s['peaks'], float)
        print(f"vista {s['view']}: {s['adduct']} {s['ionization_mode']} {s['instrument_type']} CE={s['collision_energy_ev']} "
              f"precursor {s['precursor_mz']:.5f} -> M neutra {m:.5f}; {len(pe)} picos")
        top = pe[np.argsort(-pe[:, 1])][:a.top] if len(pe) else []
        print('  mz:int  ' + '  '.join(f'{x:.4f}:{y:.3f}' for x, y in top))
        if len(pe):
            near = pe[np.abs(pe[:, 0] - s['precursor_mz']) <= 0.06]
            if len(near):
                obs = near[np.argmax(near[:, 1])]
                print(f"  pico del precursor en MS2: {obs[0]:.5f} (int {obs[1]:.3f}), {1e6 * (obs[0] - s['precursor_mz']) / s['precursor_mz']:+.1f} ppm frente al precursor declarado; M neutra con ese pico {obs[0] - (m - 0 if False else 0) - (s['precursor_mz'] - m):.5f}")
            else:
                print('  sin pico del precursor en MS2 (+-0.06 Da)')
    if len(ms) > 1:
        print(f'M neutra media {np.mean(ms):.5f}, dispersion {1e6 * (max(ms) - min(ms)) / np.mean(ms):.1f} ppm')


def enumerate_formulas(mass, ppm, elements):
    tol = mass * ppm * 1e-6
    hetero = [e for e in elements if e not in ('C', 'H')]
    caps = {'N': 12, 'O': 30, 'P': 3, 'S': 4, 'F': 12, 'Cl': 5, 'Br': 3, 'I': 3, 'Si': 3, 'B': 2, 'Se': 1}
    ranges = [range(0, min(caps.get(e, 3), int(mass / M[e]) + 1) + 1) for e in hetero]
    combos = np.array(list(itertools.product(*ranges)), dtype=np.int32) if hetero else np.zeros((1, 0), np.int32)
    hm = combos @ np.array([M[e] for e in hetero]) if hetero else np.zeros(1)
    keep = hm <= mass + tol
    combos, hm = combos[keep], hm[keep]
    res = []
    for nC in range(0, int(mass / 12) + 1):
        rest = mass - hm - 12 * nC
        nH = np.rint(rest / M['H']).astype(int)
        ok = (nH >= 0) & (nH <= 4 * nC + 6)
        err = np.abs(rest - nH * M['H'])
        ok &= err <= tol
        for i in np.flatnonzero(ok):
            c = {'C': nC, 'H': int(nH[i])}
            c.update({e: int(combos[i, j]) for j, e in enumerate(hetero) if combos[i, j]})
            res.append((c, (fmass(c) - mass) / mass * 1e6))
    out = []
    for c, e in res:
        r = rdbe(c)
        if r < 0 or abs(r - round(r)) > 1e-6:
            continue  # neutral even-electron molecule: integer RDBE >= 0
        nC = c.get('C', 0)
        flags = []
        if nC:
            hc = c['H'] / nC
            if not 0.2 <= hc <= 3.1:
                flags.append('H/C')
            for el, lim in (('N', 1.3), ('O', 1.2), ('P', 0.3), ('S', 0.8), ('F', 1.5), ('Cl', 0.8), ('Br', 0.8)):
                if c.get(el, 0) / nC > lim:
                    flags.append(f'{el}/C')
        else:
            flags.append('sinC')
        out.append(dict(formula=fstr(c), ppm=round(e, 2), rdbe=r, flags=flags, counts=c))
    het = lambda c: c.get('P', 0) + c.get('S', 0) + sum(c.get(x, 0) for x in ('F', 'Cl', 'Br', 'I', 'Si', 'B', 'Se'))
    out.sort(key=lambda x: (len(x['flags']) > 0, het(x['counts']), abs(x['ppm'])))
    return out


def _catalog_df():
    import pandas as pd
    return pd.read_parquet(ROOT / 'experiments/r35_open_retrieval/catalogue/representations.parquet')


def cmd_formulas(a):
    pk = load(a.case)
    m = float(np.mean(neutral_masses(pk))) if a.mass is None else a.mass
    els = list(a.elements)
    els = re.findall(r'[A-Z][a-z]?', a.elements)
    if a.halogens:
        els += ['F', 'Cl', 'Br', 'I']
    if a.extra:
        els += [x for x in a.extra.split(',') if x]
    res = enumerate_formulas(m, a.ppm, sorted(set(els), key=els.index))
    cat_counts = collections.Counter()
    if a.catalog:
        from rdkit.Chem import rdMolDescriptors as D
        from rdkit import Chem
        df = _catalog_df()
        w = df[(df.mass - m).abs() <= m * a.ppm * 1e-6]
        for s, src in zip(w.smiles, w.source):
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                cat_counts[D.CalcMolFormula(mol)] += 1
    print(f'M neutra {m:.5f}; ventana {a.ppm} ppm; elementos {els}; {len(res)} formulas (primero sin banderas)')
    for r in res[:a.top]:
        extra = ''
        if a.catalog:
            extra += f" catalogo_local={cat_counts.get(r['formula'], 0)}"
        if a.pubchem_counts:
            extra += f" pubchem={len(pc.formula_cids(r['formula']))}"
        print(f"{r['formula']:<18} ppm {r['ppm']:+.2f} RDBE {r['rdbe']:.0f} {'banderas ' + ','.join(r['flags']) if r['flags'] else ''}{extra}")


def ion_formula(neutral, adduct):
    c = collections.Counter(neutral)
    comp, z = ADD[adduct]
    for e, n in comp.items():
        c[e] += n
    return {e: n for e, n in c.items() if n > 0}, z


def sub_formulas(parent, max_mass):
    els = [e for e in parent if parent[e] > 0]
    arr = np.zeros((1, 0), np.int16)
    mass = np.zeros(1)
    for j, e in enumerate(els):
        n = parent[e]
        new_arr, new_mass = [], []
        for k in range(n + 1):
            mm = mass + k * M[e]
            keep = mm <= max_mass + 0.01
            if not keep.any():
                break
            new_arr.append(np.hstack([arr[keep], np.full((keep.sum(), 1), k, np.int16)]))
            new_mass.append(mm[keep])
        arr, mass = np.vstack(new_arr), np.concatenate(new_mass)
    return els, arr, mass


def cmd_annotate(a):
    pk = load(a.case)
    neutral = parse_f(a.formula)
    for s in pk['spectra']:
        if a.view and s['view'] != a.view:
            continue
        if s['adduct'] not in ADD:
            print('aducto no soportado', s['adduct']); continue
        ion, z = ion_formula(neutral, s['adduct'])
        pe = np.array(s['peaks'], float)
        pe = pe[pe[:, 1] >= a.min_int]
        els, arr, mass = sub_formulas(ion, s['precursor_mz'] + 1)
        ionm = mass - z * E
        tot = pe[:, 1].sum() if len(pe) else 1
        expl = 0.0
        print(f"vista {s['view']} {s['adduct']}: ion precursor {fstr(ion)} teorico {fmass(ion) - z * E:.5f} observado {s['precursor_mz']:.5f} "
              f"({(s['precursor_mz'] - (fmass(ion) - z * E)) / s['precursor_mz'] * 1e6:+.1f} ppm)")
        order = np.argsort(-pe[:, 1])[:a.top]
        for i in sorted(order, key=lambda i: -pe[i, 0]):
            mz, it = pe[i]
            tol = max(a.abs_tol, mz * a.ppm * 1e-6)
            hit = np.flatnonzero(np.abs(ionm - mz) <= tol)
            hyp = []
            for h in hit[np.argsort(np.abs(ionm[hit] - mz))][:3]:
                c = {e: int(arr[h, j]) for j, e in enumerate(els) if arr[h, j]}
                r = rdbe(c)
                if r < -0.5:
                    continue
                loss = {e: ion.get(e, 0) - c.get(e, 0) for e in ion}
                hyp.append(f"{fstr(c)}{'+' if z > 0 else '-'} ({(mz - ionm[h]) / mz * 1e6:+.1f}ppm, {'EE' if abs(r - round(r)) > 0.1 else 'OE'}, perdida {fstr(loss) or '-'})")
            if hyp:
                expl += it
            print(f"  {mz:10.4f} {it:6.3f}  " + (' | '.join(hyp) if hyp else 'sin subformula'))
        print(f"  intensidad explicada (picos listados) {expl / max(pe[order, 1].sum(), 1e-9):.2f}")


LOSSES = {'H2O': 'H2O', 'NH3': 'NH3', 'CO': 'CO', 'CO2': 'CO2', 'HCOOH': 'CH2O2', 'CH3OH': 'CH4O', 'CH2O': 'CH2O',
          'C2H4': 'C2H4', 'cetena/acetilo': 'C2H2O', 'acido acetico': 'C2H4O2', 'CH4': 'CH4', 'CH3 radical': 'CH3',
          'HCN': 'HCN', 'C3H6': 'C3H6', 'C4H8': 'C4H8', 'isopreno C5H8': 'C5H8', 'hexosa': 'C6H10O5',
          'desoxihexosa': 'C6H10O4', 'pentosa': 'C5H8O4', 'acido hexuronico': 'C6H8O6', 'hexosa+H2O': 'C6H12O6',
          'dihexosa': 'C12H20O10', 'malonilo': 'C3H2O3', 'cumaroilo': 'C9H6O2', 'cafeoilo': 'C9H6O3',
          'feruloilo': 'C10H8O3', 'sinapoilo': 'C11H10O4', 'galoilo': 'C7H4O4', 'benzoilo': 'C7H4O', 'cinamoilo': 'C9H6O',
          'SO3': 'SO3', 'H2SO4': 'H2O4S', 'HPO3': 'HO3P', 'H3PO4': 'H3O4P', 'C2H2': 'C2H2', 'C6H6': 'C6H6',
          'tolueno C7H8': 'C7H8', 'HCl': 'ClH', 'HBr': 'BrH', 'HF': 'FH', 'metilamina': 'CH5N', 'dimetilamina': 'C2H7N',
          'trimetilamina': 'C3H9N', 'fosfocolina': 'C5H14NO4P', 'H2S': 'H2S', 'CH3SH': 'CH4S', 'C2H5OH': 'C2H6O',
          'H2': 'H2', 'CO+H2O': 'CH2O2', 'urea/CONH': 'CHNO', 'glicina': 'C2H5NO2'}
DIAG_POS = {'C7H7+ tropilio/bencilo': 91.05423, 'C6H5+ fenilo': 77.03858, 'C7H5O+ benzoilo': 105.03349,
            'C8H9+': 105.06988, 'C7H5O2+ hidroxibenzoilo': 121.02841, 'C7H5O3+ dihidroxibenzoilo': 137.02332,
            'C7H5O4+ (anillo A flavonoide 5,7-diOH / galoilo)': 153.01824, 'C9H7O2+ cumaroilo': 147.04406,
            'C9H7O3+ cafeoilo': 163.03897, 'C10H9O3+ feruloilo': 177.05462, 'C4H5O2+ azucar': 85.02841,
            'C6H7O3+ hexosa': 127.03897, 'C6H9O4+ hexosa-H2O': 145.04954, 'C6H11O5+ oxonio hexosa': 163.06010,
            'C5H9+ isoprenilo': 69.06988, 'C6H9+': 81.06988, 'C7H11+': 95.08553, 'C8H13+': 109.10118,
            'C9H15+': 123.11683, 'fosfocolina C5H15NO4P+': 184.07332, 'colina C5H14NO+': 104.10699,
            'C5H12N+ inmonio Leu/Ile': 86.09643, 'C4H8N+ pirrolidinio/Pro': 70.06513, 'C4H10N+ inmonio Val': 72.08078,
            'C8H10N+ inmonio Phe': 120.08078, 'C8H10NO+ inmonio Tyr': 136.07569, 'C9H8N+ quinolinio/indol': 130.06513,
            'C10H10N+ metilindol': 144.08078, 'C3H8N+ dimetilaminometilo': 58.06513, 'C6H12N+ piperidinio': 98.09643}
DIAG_NEG = {'HSO4-': 96.96010, 'SO3-': 79.95736, 'PO3-': 78.95905, 'H2PO4-': 96.96962, 'acetato C2H3O2-': 59.01385,
            'formiato CHO2-': 44.99820, 'hexosa-H2O C6H9O5-': 161.04555, 'hexosa C6H11O6-': 179.05611,
            'quinato C7H11O6-': 191.05611, 'quinato-H2O C7H9O5-': 173.04555, 'C8H7O2- (cafeico-CO2)': 135.04515,
            'cafeato C9H7O4-': 179.03498, 'cumarato C9H7O3-': 163.04007, 'ferulato C10H9O4-': 193.05063,
            'C7H3O4- (1,3A- flavonoide)': 151.00368, 'galato C7H5O5-': 169.01425, 'pirogalol C6H5O3-': 125.02442,
            'palmitato C16H31O2-': 255.23295, 'oleato C18H33O2-': 281.24860, 'linoleato C18H31O2-': 279.23295,
            'estearato C18H35O2-': 283.26425}


def cmd_losses(a):
    pk = load(a.case)
    lib = {k: fmass(parse_f(v)) for k, v in LOSSES.items()}
    for s in pk['spectra']:
        if a.view and s['view'] != a.view:
            continue
        pe = np.array(s['peaks'], float)
        if not len(pe):
            continue
        pe = pe[pe[:, 1] >= a.min_int]
        top = pe[np.argsort(-pe[:, 1])][:a.top]
        prec = s['precursor_mz']
        tol = max(0.005, prec * 10e-6)
        print(f"vista {s['view']} {s['adduct']} precursor {prec:.4f}")
        print('  perdidas desde el precursor:')
        for mz, it in sorted(top, key=lambda x: -x[0]):
            d = prec - mz
            names = [k for k, v in lib.items() if abs(d - v) <= tol]
            names += [f'{k1}+{k2}' for (k1, v1), (k2, v2) in itertools.combinations_with_replacement(lib.items(), 2)
                      if abs(d - v1 - v2) <= tol and len(names) < 4][:3]
            print(f'    {mz:10.4f} ({it:.3f})  delta {d:9.4f}  ' + (', '.join(names[:5]) if names else ''))
        print('  diferencias entre picos principales (solo las que coinciden con el diccionario):')
        tp = sorted(top[:15], key=lambda x: -x[0])
        for (m1, i1), (m2, i2) in itertools.combinations(tp, 2):
            d = m1 - m2
            names = [k for k, v in lib.items() if abs(d - v) <= max(0.005, m1 * 10e-6)]
            if names:
                print(f'    {m1:.4f} -> {m2:.4f}  delta {d:.4f}  {", ".join(names)}')
        diag = DIAG_POS if s['ionization_mode'] == 'positive' else DIAG_NEG
        hits = []
        for name, v in diag.items():
            j = np.flatnonzero(np.abs(pe[:, 0] - v) <= max(0.005, v * 10e-6))
            if len(j):
                hits.append(f'{name} @ {pe[j[0], 0]:.4f} (int {pe[j, 1].max():.3f})')
        print('  iones diagnosticos del diccionario: ' + ('; '.join(hits) if hits else 'ninguno'))


def score_smiles(pk, smiles):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as D
    sys.path.insert(0, str(ROOT / 'experiments/r1_energy_isomers'))
    sys.path.insert(0, str(ROOT / 'experiments/r10_r8_confirmation_0479_gpu/upload'))
    import fragment_engine as fe
    from metric_key import metric_key
    ms = neutral_masses(pk)
    m0 = float(np.mean(ms))
    fs = fe.score_molecule(frag_specs(pk), list(smiles), cache={})
    rows = []
    for s, f in zip(smiles, fs):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            rows.append(dict(smiles=s, valid=False)); continue
        mm = D.CalcExactMolWt(mol)
        rows.append(dict(smiles=s, valid=True, formula=D.CalcMolFormula(mol), mass=mm, ppm=(mm - m0) / m0 * 1e6,
                         key=metric_key(s), frag=f if f is not None else -1, charge=Chem.GetFormalCharge(mol)))
    return rows


def cmd_score(a):
    pk = load(a.case)
    smiles = list(a.smiles or [])
    if a.file:
        smiles += [l.split(',')[0].strip() for l in Path(a.file).read_text(encoding='utf-8').splitlines() if l.strip()]
    rows = score_smiles(pk, smiles)
    for r in rows:
        if not r['valid']:
            print('INVALIDO', r['smiles']); continue
        print(f"frag {r['frag']:.3f}  {r['formula']:<16} ppm {r['ppm']:+7.1f}  carga {r['charge']}  clave {r['key']}  {r['smiles']}")


def cmd_catalog(a):
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors as D
    pk = load(a.case)
    m = float(np.mean(neutral_masses(pk)))
    df = _catalog_df()
    w = df[(df.mass - m).abs() <= m * a.ppm * 1e-6].copy()
    if a.source != 'any':
        bit = 1 if a.source == 'train' else 2
        w = w[(w.source & bit) > 0]
    w['formula'] = [D.CalcMolFormula(Chem.MolFromSmiles(s)) for s in w.smiles]
    if a.formula:
        w = w[w.formula == a.formula]
    w = w.drop_duplicates('key')
    print(f'catalogo local (train=1, COCONUT=2): {len(w)} identidades en {a.ppm} ppm de {m:.5f}')
    print('formulas: ' + ', '.join(f'{k}:{v}' for k, v in w.formula.value_counts().head(15).items()))
    if a.score and len(w):
        sc = score_smiles(pk, w.smiles.tolist()[:a.limit])
        fr = {r['smiles']: r.get('frag', -1) for r in sc}
        w['frag'] = [fr.get(s, np.nan) for s in w.smiles]
        w = w.sort_values('frag', ascending=False)
    for r in w.head(a.limit).itertuples():
        print(f"{'frag %.3f ' % r.frag if a.score else ''}{r.formula:<16} fuente {r.source} clave {r.key}  {r.smiles}")
    if a.out:
        od = EXP / 'work' / a.case; od.mkdir(parents=True, exist_ok=True)
        w.to_csv(od / a.out, index=False); print('guardado', od / a.out)


def cmd_pubchem(a):
    import pandas as pd
    pk = load(a.case)
    cids = pc.formula_cids(a.formula)
    print(f'PubChem {a.formula}: {len(cids)} CID')
    props = pc.properties(cids[:a.limit])
    df = pd.DataFrame(props)
    if df.empty:
        return
    for c in ('PatentCount', 'LiteratureCount'):
        if c not in df:
            df[c] = 0
    df[['PatentCount', 'LiteratureCount']] = df[['PatentCount', 'LiteratureCount']].fillna(0).astype(int)
    sys.path.insert(0, str(ROOT / 'experiments/r10_r8_confirmation_0479_gpu/upload'))
    from metric_key import metric_key
    df['key'] = [metric_key(s) for s in df.ConnectivitySMILES]
    df = df.dropna(subset=['key'])
    df['pop'] = df.PatentCount + df.LiteratureCount
    df = df.sort_values('pop', ascending=False).drop_duplicates('key')
    print(f'{len(df)} identidades unicas por clave (de {min(len(cids), a.limit)} CID leidos)')
    if a.score:
        sc = score_smiles(pk, df.ConnectivitySMILES.tolist())
        df['frag'] = [r.get('frag', -1) for r in sc]
    sort = ['frag', 'pop'] if a.score and a.sort == 'frag' else ['pop']
    df = df.sort_values(sort, ascending=False)
    for r in df.head(a.show).itertuples():
        print(f"CID {r.CID:<10} pat {r.PatentCount:<6} lit {r.LiteratureCount:<6} {'frag %.3f ' % r.frag if a.score else ''}{str(r.Title)[:40]:<40} {r.ConnectivitySMILES}")
    if a.out:
        od = EXP / 'work' / a.case; od.mkdir(parents=True, exist_ok=True)
        df.to_csv(od / a.out, index=False); print('guardado', od / a.out)


def cmd_pubchem_mass(a):
    pk = load(a.case)
    m = float(np.mean(neutral_masses(pk)))
    lo, hi = m * (1 - a.ppm * 1e-6), m * (1 + a.ppm * 1e-6)
    cids, total = pc.mass_range_cids(lo, hi, retmax=a.limit)
    print(f'PubChem masa monoisotopica {lo:.5f}-{hi:.5f}: {total} CID en total; leidos {len(cids)}')
    props = pc.properties(cids, props='MolecularFormula')
    cnt = collections.Counter(p.get('MolecularFormula') for p in props)
    print('formulas (CID leidos): ' + ', '.join(f'{k}:{v}' for k, v in cnt.most_common(a.show)))


ANALOG = {}


def _analog_index():
    if not ANALOG:
        import pandas as pd
        d = HERE / 'analog_index'
        for n in ('prec', 'mode', 'adduct', 'lib', 'ident', 'mz', 'w'):
            ANALOG[n] = np.load(d / f'{n}.npy', mmap_mode='r')
        ANALOG['ids'] = pd.read_parquet(d / 'identities.parquet')
        ANALOG['man'] = json.loads((d / 'manifest.json').read_text())
    return ANALOG


MODS = {'+O': 'O', '+CH2': 'CH2', '+H2': 'H2', '+C2H2O (acetilo)': 'C2H2O', '+hexosa': 'C6H10O5',
        '+desoxihexosa': 'C6H10O4', '+pentosa': 'C5H8O4', '+hexuronico': 'C6H8O6', '+C5H8 (prenilo)': 'C5H8',
        '+SO3': 'SO3', '+CH2O': 'CH2O', '+CO2': 'CO2', '+NH': 'HN', '+C2H4': 'C2H4', '+CO': 'CO', '+H2O': 'H2O',
        '+O2': 'O2', '+CH2O2': 'CH2O2', '+cumaroilo': 'C9H6O2', '+cafeoilo': 'C9H6O3', '+galoilo': 'C7H4O4',
        '+malonilo': 'C3H2O3', '+C6H10O5x2': 'C12H20O10', '+Cl-H': 'Cl', '+CH3O (metoxi por H)': 'CH2O'}


def cmd_analogs(a):
    X = _analog_index()
    pk = load(a.case)
    ids = X['ids']
    mono = ids.mono_mass.to_numpy()
    inv_add = {v: k for k, v in X['man']['adducts'].items()}
    inv_lib = {v: k for k, v in X['man']['libs'].items()}
    modm = {k: fmass(parse_f(v)) for k, v in MODS.items()}
    results = collections.defaultdict(lambda: [0.0, 0, None, None])
    for s in pk['spectra']:
        if a.view and s['view'] != a.view:
            continue
        pe = np.array(s['peaks'], float)
        pe = pe[(pe[:, 0] < s['precursor_mz'] - 0.5) & (pe[:, 1] >= 0.01)]
        if not len(pe):
            continue
        pe = pe[np.argsort(-pe[:, 1])][:16]
        qm, qw = pe[:, 0], np.sqrt(pe[:, 1]); qw = qw / np.linalg.norm(qw)
        mode = 1 if s['ionization_mode'] == 'positive' else -1
        sh, z = add_shift(s['adduct']) if s['adduct'] in ADD else (0, mode)
        mq = s['precursor_mz'] - sh
        an_m = mono[np.asarray(X['ident'])]
        cand = np.flatnonzero((np.asarray(X['mode']) == mode) & (np.abs(an_m - mq) <= a.window))
        if a.same_adduct:
            code = X['man']['adducts'].get(s['adduct'])
            cand = cand[np.asarray(X['adduct'])[cand] == code]
        prec = np.asarray(X['prec'])
        for st in range(0, len(cand), 60000):
            ix = cand[st:st + 60000]
            cm = np.asarray(X['mz'][ix], np.float32); cw = np.asarray(X['w'][ix], np.float32)
            dp = (s['precursor_mz'] - prec[ix]).astype(np.float32)
            direct = np.abs(cm[:, None, :] - qm[None, :, None].astype(np.float32)) <= a.tol
            shifted = np.abs(cm[:, None, :] + dp[:, None, None] - qm[None, :, None].astype(np.float32)) <= a.tol
            match = (direct | shifted) & (cm[:, None, :] > 0)
            prod = np.where(match, cw[:, None, :] * qw[None, :, None].astype(np.float32), 0)
            sc = prod.max(axis=2).sum(axis=1)
            nmatch = match.any(axis=2).sum(axis=1)
            good = np.flatnonzero((sc >= a.min_score) & (nmatch >= a.min_peaks))
            idn = np.asarray(X['ident'])[ix[good]]
            for g, i in zip(good, idn):
                r = results[int(i)]
                if sc[g] > r[0]:
                    results[int(i)] = [float(sc[g]), int(nmatch[g]), int(ix[g]), s['view']]
    top = sorted(results.items(), key=lambda kv: -kv[1][0])[:a.top]
    m0 = float(np.mean(neutral_masses(pk)))
    print(f'analogos en train (|delta M| <= {a.window} Da, tol {a.tol}); {len(results)} identidades con puntuacion >= {a.min_score}')
    for i, (sc, nm, row, view) in top:
        r = ids.iloc[i]
        dm = m0 - r.mono_mass
        names = [k for k, v in modm.items() if abs(abs(dm) - v) <= 0.006]
        sign = '' if dm >= 0 else '(analogo mas pesado) '
        print(f"cos~{sc:.3f} picos {nm:2d} dM {dm:+9.4f} {sign}{','.join(names)}  {r.formula:<16} {inv_lib.get(int(X['lib'][row]), '?')} "
              f"{inv_add.get(int(X['adduct'][row]), '?')}  {r.smiles}")


def cmd_similar(a):
    cids = pc.similarity_cids(a.smiles, a.threshold, a.limit)
    props = pc.properties(cids[:a.limit])
    print(f'PubChem similitud >= {a.threshold}: {len(cids)} CID')
    for p in sorted(props, key=lambda p: -((p.get('PatentCount') or 0) + (p.get('LiteratureCount') or 0)))[:a.show]:
        print(f"CID {p['CID']} {p.get('MolecularFormula')} pat {p.get('PatentCount')} lit {p.get('LiteratureCount')} {str(p.get('Title'))[:40]} {p.get('ConnectivitySMILES')}")


def cmd_substructure(a):
    q = a.smarts or a.smiles
    cids = pc.substructure_cids(q, a.limit, smarts=bool(a.smarts))
    props = pc.properties(cids)
    if a.formula:
        props = [p for p in props if p.get('MolecularFormula') == a.formula]
    print(f'PubChem subestructura: {len(cids)} CID; {len(props)} tras filtro de formula')
    for p in sorted(props, key=lambda p: -((p.get('PatentCount') or 0) + (p.get('LiteratureCount') or 0)))[:a.show]:
        print(f"CID {p['CID']} {p.get('MolecularFormula')} pat {p.get('PatentCount')} lit {p.get('LiteratureCount')} {str(p.get('Title'))[:40]} {p.get('ConnectivitySMILES')}")


def cmd_key(a):
    sys.path.insert(0, str(ROOT / 'experiments/r10_r8_confirmation_0479_gpu/upload'))
    from metric_key import metric_key
    for s in a.smiles:
        print(metric_key(s), s)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='cmd', required=True)
    x = sp.add_parser('info'); x.add_argument('case'); x.add_argument('--top', type=int, default=20)
    x = sp.add_parser('formulas'); x.add_argument('case'); x.add_argument('--ppm', type=float, default=5)
    x.add_argument('--elements', default='CHNOPS'); x.add_argument('--halogens', action='store_true')
    x.add_argument('--extra', default=''); x.add_argument('--top', type=int, default=40); x.add_argument('--mass', type=float)
    x.add_argument('--catalog', action='store_true'); x.add_argument('--pubchem-counts', action='store_true')
    x = sp.add_parser('annotate'); x.add_argument('case'); x.add_argument('--formula', required=True)
    x.add_argument('--ppm', type=float, default=10); x.add_argument('--abs-tol', type=float, default=0.003)
    x.add_argument('--view', type=int); x.add_argument('--top', type=int, default=30); x.add_argument('--min-int', type=float, default=0.01)
    x = sp.add_parser('losses'); x.add_argument('case'); x.add_argument('--view', type=int); x.add_argument('--top', type=int, default=25)
    x.add_argument('--min-int', type=float, default=0.01)
    x = sp.add_parser('catalog'); x.add_argument('case'); x.add_argument('--ppm', type=float, default=10)
    x.add_argument('--formula'); x.add_argument('--source', choices=['any', 'train', 'coconut'], default='any')
    x.add_argument('--limit', type=int, default=60); x.add_argument('--score', action='store_true'); x.add_argument('--out')
    x = sp.add_parser('pubchem'); x.add_argument('case'); x.add_argument('--formula', required=True)
    x.add_argument('--limit', type=int, default=4000); x.add_argument('--show', type=int, default=40)
    x.add_argument('--score', action='store_true'); x.add_argument('--sort', choices=['frag', 'pop'], default='frag'); x.add_argument('--out')
    x = sp.add_parser('pubchem-mass'); x.add_argument('case'); x.add_argument('--ppm', type=float, default=5)
    x.add_argument('--limit', type=int, default=5000); x.add_argument('--show', type=int, default=30)
    x = sp.add_parser('score'); x.add_argument('case'); x.add_argument('--smiles', nargs='*'); x.add_argument('--file')
    x = sp.add_parser('analogs'); x.add_argument('case'); x.add_argument('--window', type=float, default=200)
    x.add_argument('--top', type=int, default=25); x.add_argument('--tol', type=float, default=0.01)
    x.add_argument('--view', type=int); x.add_argument('--same-adduct', action='store_true')
    x.add_argument('--min-score', type=float, default=0.3); x.add_argument('--min-peaks', type=int, default=3)
    x = sp.add_parser('similar'); x.add_argument('--smiles', required=True); x.add_argument('--threshold', type=int, default=90)
    x.add_argument('--limit', type=int, default=500); x.add_argument('--show', type=int, default=40)
    x = sp.add_parser('substructure'); x.add_argument('--smiles'); x.add_argument('--smarts'); x.add_argument('--formula')
    x.add_argument('--limit', type=int, default=5000); x.add_argument('--show', type=int, default=40)
    x = sp.add_parser('key'); x.add_argument('smiles', nargs='+')
    a = p.parse_args()
    {'info': cmd_info, 'formulas': cmd_formulas, 'annotate': cmd_annotate, 'losses': cmd_losses, 'catalog': cmd_catalog,
     'pubchem': cmd_pubchem, 'pubchem-mass': cmd_pubchem_mass, 'score': cmd_score, 'analogs': cmd_analogs,
     'similar': cmd_similar, 'substructure': cmd_substructure, 'key': cmd_key}[a.cmd](a)


if __name__ == '__main__':
    main()
