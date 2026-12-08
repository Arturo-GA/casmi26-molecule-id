"""Contratos de MEDCHEM_SOURCE_20261206 que no miran el panel: vocabularios, SMARTS y metricas.

Uso: .venv\\Scripts\\python.exe -I experiments\\medchem_source_20261206\\check_contracts.py
"""
import hashlib
import sys

import numpy as np
from rdkit import Chem

sys.path.insert(0, __file__.rsplit('\\', 1)[0] if '\\' in __file__ else __file__.rsplit('/', 1)[0])
import lib  # noqa: E402

ok = 0
fail = []


def check(cond, msg):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(msg)


# 1. tamanos y copia literal de derive.py
check(len(lib.V_NP) == 46, f'V_NP tiene {len(lib.V_NP)} entradas, se esperaban 46 (dehexose2 repite dehexose)')
check(len(lib.V_MC) == 51, f'V_MC tiene {len(lib.V_MC)} transformaciones, se esperaban 51')
check(not set(lib.V_MC) & set(lib.V_NP), 'nombres repetidos entre V_NP y V_MC')
print('derive.py sha256', hashlib.sha256(lib.DERIVE_PATH.read_bytes()).hexdigest())

# 2. cada SMARTS de V_MC: produce al menos un producto en su molecula de juguete y la masa coincide con el delta
TOY = {
    'F_arom': 'c1ccccc1C', 'Cl_arom': 'c1ccccc1C', 'Br_arom': 'c1ccccc1C',
    'F_to_Cl': 'Fc1ccccc1', 'Cl_to_F': 'Clc1ccccc1', 'Cl_to_Br': 'Clc1ccccc1', 'Br_to_Cl': 'Brc1ccccc1',
    'F_to_Br': 'Fc1ccccc1', 'Br_to_F': 'Brc1ccccc1', 'de_F': 'Fc1ccccc1C', 'de_Cl': 'Clc1ccccc1C',
    'de_Br': 'Brc1ccccc1C', 'CF3_arom': 'c1ccccc1C', 'Me_to_CF3': 'Cc1ccccc1O', 'CF3_to_Me': 'FC(F)(F)c1ccccc1O',
    'Me_to_Cl': 'Cc1ccccc1O', 'Cl_to_Me': 'Clc1ccccc1O', 'OMe_to_Cl': 'COc1ccccc1C', 'Cl_to_OMe': 'Clc1ccccc1C',
    'OMe_to_F': 'COc1ccccc1C', 'F_to_OMe': 'Fc1ccccc1C', 'CN_arom': 'c1ccccc1C',
    'aza6': 'c1ccccc1C', 'deaza6': 'c1ccncc1C', 'o_to_s5': 'c1ccoc1C', 's_to_o5': 'c1ccsc1C', 'nH_to_o5': 'c1cc[nH]c1C',
    'o_to_nH5': 'c1ccoc1C', 'nH_to_s5': 'c1cc[nH]c1C', 's_to_nH5': 'c1ccsc1C',
    'CH2_to_O_ring': 'CN1CCCCC1', 'O_to_CH2_ring': 'CN1CCOCC1', 'CH2_to_NH_ring': 'CN1CCCCC1',
    'NH_to_CH2_ring': 'CN1CCNCC1', 'CH2_to_S_ring': 'CN1CCCCC1', 'S_to_CH2_ring': 'CN1CCSCC1',
    'O_to_NH_ring': 'CN1CCOCC1', 'NH_to_O_ring': 'CN1CCNCC1',
    'Me_to_Et_N': 'CN(C)c1ccccc1', 'Me_to_Et_O': 'COc1ccccc1', 'Me_to_Et_C': 'Cc1ccccc1', 'Et_to_Me_N': 'CCN(C)c1ccccc1',
    'Et_to_Me_O': 'CCOc1ccccc1', 'Et_to_Me_C': 'CCc1ccccc1', 'NH_to_NEt': 'NCc1ccccc1',
    'ester_to_amide': 'CC(=O)OCc1ccccc1', 'amide_to_ester': 'CC(=O)NCc1ccccc1', 'acid_to_amide': 'OC(=O)c1ccccc1',
    'amide_to_acid': 'NC(=O)c1ccccc1', 'OH_to_NH2_arom': 'Oc1ccccc1', 'NH2_to_OH_arom': 'Nc1ccccc1',
}
EXPECT = {   # producto esperado (canonico) para algunas transformaciones
    'deaza6': 'Cc1ccccc1', 'aza6': None, 'nH_to_o5': 'Cc1ccco1', 'o_to_nH5': 'Cc1ccc[nH]1', 'nH_to_s5': 'Cc1cccs1',
    'CH2_to_O_ring': None, 'O_to_CH2_ring': 'CN1CCCCC1', 'NH_to_O_ring': 'CN1CCOCC1', 'O_to_NH_ring': 'CN1CCNCC1',
    'de_Cl': 'Cc1ccccc1', 'F_to_Cl': 'Clc1ccccc1', 'Me_to_CF3': 'Oc1ccccc1C(F)(F)F', 'CF3_to_Me': 'Cc1ccccc1O',
    'ester_to_amide': 'CC(=O)NCc1ccccc1', 'amide_to_ester': 'CC(=O)OCc1ccccc1', 'acid_to_amide': 'NC(=O)c1ccccc1',
    'Et_to_Me_N': 'CN(C)c1ccccc1', 'Me_to_Et_O': 'CCOc1ccccc1', 'NH_to_NEt': 'CCNCc1ccccc1',
}
check(set(TOY) == set(lib.V_MC), f'juguetes sin cubrir: {set(lib.V_MC) ^ set(TOY)}')
for name, smi in TOY.items():
    mol = Chem.MolFromSmiles(smi)
    prods = lib.apply_transform(mol, 'MC', name)
    check(len(prods) > 0, f'{name}: sin productos sobre {smi}')
    m0 = lib.exact_mass(smi)
    for p in prods:
        dm = lib.exact_mass(p) - m0
        check(abs(dm - lib.DELTAS['MC'][name]) < 1e-4, f'{name}: masa {dm:.5f} != delta {lib.DELTAS["MC"][name]:.5f} ({p})')
    if EXPECT.get(name):
        can = Chem.MolToSmiles(Chem.MolFromSmiles(EXPECT[name]))
        check(can in prods, f'{name}: falta {can} en {prods}')
# no se crean enlaces heteroatomo-heteroatomo en los cambios de anillo saturado
for name in ('CH2_to_O_ring', 'CH2_to_NH_ring', 'CH2_to_S_ring'):
    for p in lib.apply_transform(Chem.MolFromSmiles('CN1CCCCC1'), 'MC', name):
        m = Chem.MolFromSmiles(p)
        bad = [b for b in m.GetBonds() if b.GetBeginAtom().GetSymbol() != 'C' and b.GetEndAtom().GetSymbol() != 'C']
        check(not bad, f'{name}: enlace heteroatomo-heteroatomo en {p}')

# 3. V_NP: la masa de cada transformacion coincide con su delta en una molecula donde aplica
NP_TOY = 'OC1C(O)C(OC2OC(CO)C(O)C(O)C2O)c2cc(O)c(OC)cc2C1CC(=O)OC(C)=O'
mol = Chem.MolFromSmiles(NP_TOY)
m0 = lib.exact_mass(NP_TOY)
n_np = 0
np_notes = set()
for name in lib.V_NP:
    for p in lib.apply_transform(mol, 'NP', name)[:3]:
        n_np += 1
        dm = lib.exact_mass(p) - m0
        if abs(dm - lib.DELTAS['NP'][name]) >= 1e-3:   # tabla publica tal cual: se anota, el filtro de masa lo descarta
            np_notes.add(f'{name}: producto {dm:+.5f} frente al delta declarado {lib.DELTAS["NP"][name]:+.5f}')
check(n_np > 30, f'V_NP genero solo {n_np} productos en el juguete')
for n_ in sorted(np_notes):
    print('NOTA V_NP:', n_)
check(len(np_notes) <= 3, f'mas discrepancias de V_NP que las 3 conocidas: {np_notes}')

# 4. metrica con empates
s = np.array([0.9, 0.8, 0.8, 0.8, 0.1])
rr, r, t = lib.expected_rr(s, 2)
check(abs(rr - np.mean([1 / 2, 1 / 3, 1 / 4])) < 1e-12 and r == 2 and t == 3, f'expected_rr empates: {rr}, {r}, {t}')
rr, r, t = lib.expected_rr(np.r_[np.ones(30), 0.5], 30)
check(rr == 0.0 and r == 31, 'expected_rr fuera del top 25')
rr, _, _ = lib.expected_rr(np.ones(30), 0)
check(abs(rr - np.mean([1 / k for k in range(1, 26)] + [0] * 5)) < 1e-12, 'expected_rr bloque de 30 empatados')

# 5. evidencia del padre: espectro contra si mismo = 1 y contra uno desplazado por el delta = 1
mz = np.array([50.0, 77.04, 91.05, 105.07, 120.08]); it = np.array([0.2, 0.5, 1.0, 0.4, 0.3])
a = lib.ps_consensus([(150.0, mz, it)])
b = lib.ps_consensus([(164.0157, mz + 14.0157, it)])
sc, n = lib.ps_modcos(a, a)
check(abs(sc - 1) < 1e-9 and n == 5, f'ps_modcos identico: {sc} {n}')
sc, n = lib.ps_modcos(b, a)
check(abs(sc - 1) < 1e-9 and n == 5, f'ps_modcos desplazado: {sc} {n}')

print(f'{ok} contratos OK, {len(fail)} fallos')
for f in fail:
    print('FALLO:', f)
sys.exit(1 if fail else 0)
