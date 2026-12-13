"""EXP102 / A64: do the 85 clean truths outside the top 25 have a mass story?

The hypothesis: those lists fail because the declared adduct plus the observed precursor imply a
neutral mass that does not match the truth - either the adduct is wrong, or the molecule we are
looking for is the truth plus a common loss (in-source fragmentation of a sugar, water, ammonia).

The honest obstacle, handled first: labels607.json stores the truth as an InChIKey14, not a SMILES,
and a mass cannot be computed from an InChIKey. So a SMILES has to be recovered for each truth by
matching its key against the label files that carry both. Coverage is reported before any count, and
whatever is not covered is excluded and said so rather than quietly dropped.

Controls are not optional here: the same test is repeated with fake shifts of 18.5, 20.1 and 150.0.
With ~25 candidate hypotheses and a 20 ppm window, some hits appear by chance; if the real shifts do
not clearly beat the fakes, the line closes.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog('rdApp.*')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

SPEC = R / 'exp100/out/w_base/effective_query_spectra.parquet'
A = R / 'exp100/out/w_base/submission_arm1.csv'
PROTON = 1.00727646
NA, NH4, CL = 22.98922, 18.03383, 34.96830
# neutral-mass offset for each adduct of the visible test: neutral = (precursor - offset) / 1
ADUCTOS = {
    '[M+H]+': PROTON, '[M+Na]+': NA, '[M+NH4]+': NH4, '[M-H]-': -PROTON,
    '[M+Cl]-': CL, '[M+CHO2]-': 44.99820 + PROTON - 2 * PROTON, '[M+H-H2O]+': PROTON - 18.010565,
}
REALES = {'tal cual': 0.0, 'agua 18,0106': 18.010565, 'amoniaco 17,0265': 17.026549,
          'dos aguas 36,0211': 36.021129, 'hexosa 162,0528': 162.052824,
          'desoxihexosa 146,0579': 146.057909, 'pentosa 132,0423': 132.042259}
FALSOS = {'falso 18,5': 18.5, 'falso 20,1': 20.1, 'falso 150,0': 150.0}
PPM = 20.0


def claves_a_smiles():
    """metric_key -> a SMILES, from every label file that carries both.

    First run only globbed baseline/historical_*_inputs and the ranked parquets, which covered 42 of
    the 82 truths. The panels' own label files (exp03/panel/ciead, exp07/myco_panel, exp03/panel,
    exp29, exp83/panel, exp92) carry SMILES too; c72_clases.py gathered them into one map of 1136
    keys, loaded here first so the other sources only fill gaps.
    """
    m = {}
    mapa = R / 'investigacion/mapa_inchikey14_smiles.json'
    if mapa.is_file():
        m.update(json.loads(mapa.read_text(encoding='utf-8')))
        print(f'mapa guardado: {len(m)} claves de partida')
    for p in R.glob('baseline/historical_*_inputs/labels.json'):
        for r in json.loads(p.read_text(encoding='utf-8')):
            s = r.get('smiles')
            if s:
                m.setdefault(r.get('key') or p7.mk(s), s)
    for p in list(R.rglob('casmi_blind_panel.parquet')) + list(R.rglob('*_ranked.parquet')):
        try:
            d = pd.read_parquet(p, columns=['smiles', 'metric_key'])
        except Exception:
            continue
        for s, k in d.drop_duplicates('metric_key').values:
            if isinstance(s, str) and isinstance(k, str):
                m.setdefault(k, s)
    return m


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    d = pd.read_csv(A, dtype=str, keep_default_na=False)
    listas = {mm: [p7.mk(x) for x in s.split(';')][:25] for mm, s in d.iloc[:, :2].values}
    fuera = [m for m, v in lab.items()
             if v[1] != 'np250' and m in listas and v[0] not in listas[m]]
    print(f'verdades limpias fuera del top 25: {len(fuera)}')

    k2s = claves_a_smiles()
    print(f'mapa clave -> SMILES: {len(k2s)} claves')
    masa = {}
    for m in fuera:
        s = k2s.get(lab[m][0])
        if not s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is not None:
            masa[m] = ExactMolWt(mol)
    print(f'con SMILES de la verdad y masa calculable: {len(masa)} de {len(fuera)} '
          f'({len(masa) / len(fuera):.0%}); se excluyen {len(fuera) - len(masa)} por no tener SMILES')
    if not masa:
        raise SystemExit('sin masas no hay censo; la linea queda sin medir, no cerrada')

    sp = pd.read_parquet(SPEC, columns=['molecule_id', 'adduct', 'precursor_mz'])
    esp = defaultdict(list)
    for mm, ad, pz in sp.values:
        if mm in masa:
            esp[mm].append((str(ad), float(pz)))
    print(f'con espectros: {len(esp)} moleculas, {sum(len(v) for v in esp.values())} espectros')
    print(f'aductos vistos: {dict(Counter(a for v in esp.values() for a, _ in v))}')

    def pega(obs, esperada):
        return abs(obs - esperada) / max(esperada, 1.0) * 1e6 <= PPM

    res = {}
    for nombre, shift in list(REALES.items()) + list(FALSOS.items()):
        decl, cualquiera = set(), set()
        for mm, ss in esp.items():
            objetivo = masa[mm] + shift
            for ad, pz in ss:
                if ad in ADUCTOS and pega(pz - ADUCTOS[ad], objetivo):
                    decl.add(mm)
                if any(pega(pz - off, objetivo) for off in ADUCTOS.values()):
                    cualquiera.add(mm)
        res[nombre] = (len(decl), len(cualquiera))

    print(f'\n--- cuadran dentro de {PPM:.0f} ppm (de {len(esp)} moleculas) ---')
    print(f'{"hipotesis":24s} {"aducto declarado":>17s} {"cualquier aducto":>17s}')
    for nombre in REALES:
        a_, b_ = res[nombre]
        print(f'{nombre:24s} {a_:17d} {b_:17d}')
    print('  --- controles con desplazamientos falsos ---')
    for nombre in FALSOS:
        a_, b_ = res[nombre]
        print(f'{nombre:24s} {a_:17d} {b_:17d}')

    reales_sin_talcual = max(res[n][1] for n in REALES if n != 'tal cual')
    peor_falso = max(res[n][1] for n in FALSOS)
    print(f'\nmejor hipotesis real distinta de «tal cual»: {reales_sin_talcual} | '
          f'peor control falso: {peor_falso} -> '
          f'{"la linea NO supera al control: se cierra" if reales_sin_talcual <= peor_falso else "las reales superan al control"}')

    print('\n--- por subpanel, aducto declarado, hipotesis «tal cual» ---')
    for pn in ('ciead', 'rypar', 'myco', 'mfsa', 'mycoext'):
        ms = [m for m in esp if lab[m][2] == pn]
        if not ms:
            continue
        ok = sum(1 for mm in ms if any(ad in ADUCTOS and pega(pz - ADUCTOS[ad], masa[mm])
                                       for ad, pz in esp[mm]))
        print(f'  {pn:9s} {ok:3d} de {len(ms):3d}')


if __name__ == '__main__':
    main()
