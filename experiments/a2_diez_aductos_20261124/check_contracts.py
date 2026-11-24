"""A2(a) contract checks, run before the audit and without looking at real outcomes.
1) The replicated constants equal the third-party code text (parsed with ast/regex; nothing is executed).
2) Every gate behaves as specified on synthetic molecules of known mass."""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import gates as G  # noqa: E402

ISHAN = Path(r'C:\Users\Arturo\AppData\Local\Temp\claude\eb800354dc7f5661\bdeb9e28-9b75-4666-9d53-2a188cb062a0'
             r'\scratchpad\w1\public_base\ishan')
CHEM = Path(r'C:\Kaggle\CASMI 2026\research\r67_class3_generation_audit\public_source\casmi26-v3-models\code\casmi\chem.py')
fails = []


def check(cond, msg):
    print(('OK   ' if cond else 'FAIL ') + msg)
    if not cond:
        fails.append(msg)


def dict_literal_after(path, name, line_hint=None):
    """Parse the first `name = {...}` dict literal in a file (may span lines) with ast, evaluating simple arithmetic."""
    src = path.read_text(encoding='utf-8', errors='replace')
    i = src.index(name + ' = {')
    j = src.index('}', i) + 1
    node = ast.parse(src[i:j].strip()).body[0].value
    out = {}
    for k, v in zip(node.keys, node.values):
        out[ast.literal_eval(k)] = eval(compile(ast.Expression(v), '<v>', 'eval'), {'__builtins__': {}})  # numbers only
    return out


# ---------------------------------------------------------------- 1) constants vs code text
add23 = dict_literal_after(ISHAN / 'cell_23.py', '_ADD')
check(add23 == G.D_CELL23, f'cell_23 _ADD == D_CELL23 ({len(add23)} entries; water losses absent: '
      f'{not any(a in add23 for a in ("[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"))})')
cfg = (ISHAN / 'cell_09.py').read_text(encoding='utf-8', errors='replace')
m = re.search(r'MASS_CENTER, MASS_FREE, MASS_FULL, MASS_W = ([-\d.]+), ([-\d.]+), ([-\d.]+), ([-\d.]+)', cfg)
check(m is not None and tuple(map(float, m.groups())) == (G.MASS_CENTER, G.MASS_FREE, G.MASS_FULL, G.MASS_W),
      f'cell_09 MASS_CENTER/FREE/FULL/W == {(G.MASS_CENTER, G.MASS_FREE, G.MASS_FULL, G.MASS_W)}')
m = re.search(r'MASS_LEAD_OFF, MASS_LIB_TAU = ([-\d.]+), ([-\d.]+)', cfg)
check(m is not None and float(m.group(1)) == G.MASS_LEAD_OFF, 'cell_09 MASS_LEAD_OFF == 5.0')
check("V8 = 'MASS'" in cfg, "cell_09 V8 = 'MASS' (mass prior on, RR8 reranker off)")
vt = (ISHAN / 'vt' / 'vt_core.py').read_text(encoding='utf-8', errors='replace')
check('ERR_LO, ERR_HI = -3.0, 4.6' in vt, 'vt_core ERR_LO, ERR_HI = -3.0, 4.6')
check("searchsorted(m, target / (1 + c['ERR_HI'] * 1e-6), 'left')" in vt and
      "searchsorted(m, target / (1 + c['ERR_LO'] * 1e-6), 'right')" in vt,
      'vt_core window = [target/(1+ERR_HI e-6), target/(1+ERR_LO e-6)] i.e. ERR_LO <= (target-m)/m*1e6 <= ERR_HI')
kit = (ISHAN / 'vt' / 'vt_kit_features.py').read_text(encoding='utf-8', errors='replace')
m = re.search(r'^ADDUCTS = (\[.*\])\s*$', kit, re.M)
check(m is not None and ast.literal_eval(m.group(1)) == G.KIT_VOCAB, 'vt_kit_features ADDUCTS == KIT_VOCAB')
ext = (ISHAN / 'cell_29.py').read_text(encoding='utf-8', errors='replace')
check('tol = q_prec * 10e-6 + 0.002' in ext, 'cell_29 ExtLib precursor window = 10 ppm + 0.002 Da (m/z vs m/z)')
add29 = dict_literal_after(ISHAN / 'cell_29.py', '_ADD')
ok29 = all(abs(-add29[a] - G.D_CHEM[a]) < 5e-6 for a in G.D_CHEM)
check(ok29 and set(add29) == set(G.D_CHEM), 'cell_29 veto _ADD (neutral = prec + offset) matches D_CHEM for all ten (|diff| < 5e-6 Da)')
c28 = (ISHAN / 'cell_28.py').read_text(encoding='utf-8', errors='replace')
check(c28.count("('[M+H]+', '[M-H]-')") + c28.count('("[M+H]+", "[M-H]-")') + c28.count("{'[M+H]+', '[M-H]-'}") >= 1,
      'cell_28 N-1c restricts nodes to [M+H]+ / [M-H]- (literal found)')
# chem.py element masses and electron (proton convention): rebuild the ten deltas from the parsed constants
chem = CHEM.read_text(encoding='utf-8', errors='replace')
mm = {k: float(v) for k, v in re.findall(r'\b(C|H|N|O|Na|K|Cl)=([\d.]+)', chem.split('MASS: Dict[str, float] = dict(')[1][:400])}
el = re.search(r'ELECTRON\s*=\s*([\d.]+)', chem)
check(el is not None and abs(float(el.group(1)) - G.E) < 1e-12, f'chem.py ELECTRON == {G.E}')
check(all(abs(mm[k] - v) < 1e-12 for k, v in dict(C=G.C, H=G.H, N=G.N, O=G.O, Na=G.NA, K=G.K, Cl=G.CL).items()),
      'chem.py element masses (C, H, N, O, Na, K, Cl) == gates constants')
for a in G.D_CHEM:
    check(f'"{a}"' in chem or f"'{a}'" in chem, f'chem.py ADDUCTS has the exact string {a}')
V4B = Path(r'C:\Kaggle\CASMI 2026\research\b416\external\ahmedberatozer__casmi26-v4b-models\code\fe_v4')
fc = (V4B / 'fragcaps.py').read_text(encoding='utf-8', errors='replace')
for a, (lname, lmass, cap, sm) in G.ARTIFACT_LOSSES.items():
    check(f"('{cap}', '{sm}')" in fc, f'fragcaps CAP_SMARTS {cap} == {sm}')
    check(re.search(rf"\('{lname}', {lmass}, \('{cap}',\), (True|False)\)", fc) is not None,
          f'fragcaps LOSSES ({lname}, {lmass}, ({cap},)) for the {a} partner loss')
check('LOSS_TOL_DA, LOSS_TOL_PPM = 0.005, 10.0' in (V4B / 'fams' / 'frag2.py').read_text(encoding='utf-8', errors='replace'),
      'frag2 LOSS_TOL_DA, LOSS_TOL_PPM = 0.005, 10.0')
check('prec = nm + (1.007276 * mode)' in ext, 'cell_29 Source B synthetic precursor = exact_mass + 1.007276*mode')
check('return abs(em - M) <= max(0.003, 10e-6 * M)' in ext, 'cell_29 veto tolerance max(0.003 Da, 10 ppm)')

# ---------------------------------------------------------------- 2) synthetic behaviour
M = 400.0


def mol(adducts, err_ppm=0.0, conv='hidden'):
    rows = []
    for a in adducts:
        prec = M * (1 + err_ppm * 1e-6) + G.D_CHEM[a]
        rows.append(dict(adduct=a, ionization_mode='positive' if a.endswith('+') else 'negative', prec=prec, M=M,
                         pos=a.endswith('+')))
    return pd.DataFrame(rows)


for a in G.D_CHEM:
    g = mol([a])
    t, _ = G.median_target(g, G.D_CHEM)
    check(abs(t - M) < 1e-9 and G.window_symmetric(t, M, 10) and G.window_vt(t, M), f'exact {a}: target == M, W10 and VT keep')
g = mol(['[M+H]+'], err_ppm=11.0)
t, _ = G.median_target(g, G.D_CHEM)
check(not G.window_symmetric(t, M, 10), '+11 ppm error: W10 excludes')
check(G.window_vt(G.median_target(mol(['[M+H]+'], 4.5), G.D_CHEM)[0], M) and
      not G.window_vt(G.median_target(mol(['[M+H]+'], 4.7), G.D_CHEM)[0], M) and
      G.window_vt(G.median_target(mol(['[M+H]+'], -2.9), G.D_CHEM)[0], M) and
      not G.window_vt(G.median_target(mol(['[M+H]+'], -3.1), G.D_CHEM)[0], M), 'VT window edges -3.0 / +4.6 ppm')
mp = G.mass_prior(mol(['[M-H2O+H]+', '[M-2H2O+H]+']), M)
check(not mp['has_prior'], 'water-loss-only molecule: no mass prior (cell 23 table lacks them)')
mp = G.mass_prior(mol(['[M+H]+', '[M-H2O+H]+']), M)
check(mp['has_prior'] and abs(mp['ppm']) < 0.01, 'mixed [M+H]+ + water loss: prior from [M+H]+ only, ppm ~ 0 (cell 23 rounding)')
# penalty math: ppm = (M - nm)/nm; err +2 ppm on nm -> ppm ~ -2 -> d = 0.5 -> no penalty; err -4 ppm -> ppm ~ +4 -> d = 5.5
check(G.mass_prior(mol(['[M+H]+'], 2.0), M)['penalty'] == 0.0, 'ppm -2: inside the free band, no penalty')
p = G.mass_prior(mol(['[M+H]+'], -4.0), M)
check(abs(p['penalty'] - (-0.15 * (abs(p['ppm'] + 1.5) - 3) / 5)) < 1e-12 and p['rank1_vulnerable'],
      'ppm +4: linear penalty and rank-1 vulnerable (|ppm+1.5| > 5)')
x = G.merged_item_consistency(mol(['[M+H]+', '[M+Na]+']))
check(any(i['inconsistent'] for i in x), 'merged item [M+H]+ + [M+Na]+: inconsistent (median precursor, one label)')
x = G.merged_item_consistency(mol(['[M+H]+', '[M+H]+', '[M+Na]+']))
check(not any(i['inconsistent'] for i in x), 'merged item 2x[M+H]+ + [M+Na]+: median = [M+H]+ precursor, consistent')
g = mol(['[M+H]+', '[M+Na]+', '[M+CH2O2-H]-'])
Mv = G.veto_mass(g)
check(abs(Mv - M) < 1e-4 and not G.veto_rejects(M, Mv) and G.veto_rejects(M + 21.98194, Mv),
      'ExtLib veto: median mass == M; truth passes; a Na-for-H decoy (+21.98 Da) is rejected')
print('\n' + ('ALL CONTRACTS PASS' if not fails else f'{len(fails)} FAILURES'))
sys.exit(1 if fails else 0)
