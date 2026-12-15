#!/usr/bin/env python3
"""Saneado de submission.csv: quita los puestos muertos sin anadir nada (C-11, C-13; rondas 23/29/30).

Escribe un ARCHIVO NUEVO; nunca sobrescribe el original. Cada paso es, bajo la metrica oficial,
ganancia o empate, nunca perdida:

  1. Fragmento mayor: una candidata con varios componentes (sal, hidrato) es fallo garantizado,
     porque el scorer no desala y su filtro cuenta los atomos pesados del contraion. Sustituirla
     por su fragmento mayor no puede empeorar: antes acertaba con probabilidad cero.
  2. Ilegibles fuera: lo que RDKit no puede leer nunca acierta, pero ocupa puesto.
  3. Duplicados bajo la clave de la metrica fuera (se queda el primero): el segundo nunca puede
     acertar si el primero no acierta.

Lo que queda sube de puesto. NO rellena huecos: eso es C-1/C-2 y necesita una fuente de candidatas.
Tampoco reordena nada.

    python sanear_envio.py submission.csv submission_saneada.csv
"""
import sys, csv, argparse, os

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('entrada'); ap.add_argument('salida')
    a = ap.parse_args()
    if os.path.exists(a.salida):
        print(f'FATAL: {a.salida} ya existe; no sobrescribo'); return 1
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    taut = rdMolStandardize.TautomerEnumerator()
    frag = rdMolStandardize.LargestFragmentChooser()
    v = Chem.rdBase.rdkitVersion
    print(f'rdkit {v} (el scorer fija 2026.03.3)')
    if v != '2026.03.3':
        print('AVISO: version distinta a la del scorer; ejecutar con .venv\\Scripts\\python.exe')

    def key(s):
        try:
            m = Chem.MolFromSmiles(s)
            if m is None: return None
            Chem.RemoveStereochemistry(m)
            return Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
        except (ValueError, RuntimeError, TypeError):
            return None

    rows = list(csv.DictReader(open(a.entrada, newline='', encoding='utf-8')))
    n_frag = n_ileg = n_dup = 0
    filas_tocadas = 0
    out = []
    for r in rows:
        cands = [c.strip() for c in str(r['smiles']).split(';')]
        cands = [c for c in cands if c]
        limpio, vistos = [], set()
        for c in cands:
            cc = c
            if '.' in cc:
                m = Chem.MolFromSmiles(cc)
                if m is not None:
                    try:
                        cc = Chem.MolToSmiles(frag.choose(m)); n_frag += 1
                    except (ValueError, RuntimeError, TypeError):
                        pass
            k = key(cc)
            if k is None:
                n_ileg += 1; continue
            if k in vistos:
                n_dup += 1; continue
            vistos.add(k); limpio.append(cc)
        if not limpio:                      # nunca dejar una fila vacia: tumba el envio
            limpio = [cands[0]] if cands else ['CCO']
        if limpio != cands: filas_tocadas += 1
        out.append({'molecule_id': r['molecule_id'], 'smiles': ';'.join(limpio)})

    with open(a.salida, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['molecule_id', 'smiles']); w.writeheader(); w.writerows(out)

    print(f'\nfilas: {len(rows)}, tocadas: {filas_tocadas}')
    print(f'candidatas con varios componentes sustituidas por su fragmento mayor: {n_frag}')
    print(f'candidatas ilegibles retiradas: {n_ileg}')
    print(f'candidatas duplicadas bajo la clave retiradas: {n_dup}')
    print(f'escrito: {a.salida}  (el original no se ha tocado)')
    print('Siguiente paso recomendado: validar_envio.py sobre la salida.')
    return 0

if __name__ == '__main__':
    sys.exit(main())
