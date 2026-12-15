#!/usr/bin/env python3
"""Validacion previa al envio de CASMI 2026, escrita contra el codigo oficial del scorer.

Reproduce TODAS las comprobaciones que hace kaggle.com/code/metric/casmi-mean-reciprocal-rank
(v14) y que, si fallan, tumban el envio o lo puntuan a cero en silencio, y ademas audita los
puestos muertos (duplicados bajo la clave de la metrica, SMILES ilegibles, varios componentes).

NO modifica nada: solo informa. Uso:

    python validar_envio.py submission.csv sample_submission.csv [--max-rank 25]

Salida: lineas FATAL (el envio falla o pierde puntos seguro) y lineas AVISO (puestos
desperdiciados). Codigo de salida 1 si hay algun FATAL.
"""
import sys, csv, argparse, collections

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('submission'); ap.add_argument('sample', nargs='?')
    ap.add_argument('--max-rank', type=int, default=25)
    a = ap.parse_args()

    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    taut = rdMolStandardize.TautomerEnumerator()
    v = Chem.rdBase.rdkitVersion
    print(f'rdkit {v} (el scorer fija 2026.03.3)')
    if v != '2026.03.3':
        print('AVISO: version distinta a la del scorer. La canonicalizacion de tautomeros cambia '
              'entre versiones: ejecutar con .venv\\Scripts\\python.exe, que tiene 2026.03.3.')

    def metric_key(s):
        try:
            m = Chem.MolFromSmiles(s)
            if m is None: return None
            Chem.RemoveStereochemistry(m)
            return Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
        except (ValueError, RuntimeError, TypeError):
            return None

    fatal, aviso = [], []
    rows = list(csv.DictReader(open(a.submission, newline='', encoding='utf-8')))
    if not rows: fatal.append('el envio no tiene filas')
    cols = rows[0].keys() if rows else []
    for c in ('molecule_id', 'smiles'):
        if c not in cols: fatal.append(f'falta la columna {c}')
    if fatal:
        for f in fatal: print('FATAL:', f)
        return 1

    ids = [r['molecule_id'] for r in rows]
    dup = [k for k, v in collections.Counter(ids).items() if v > 1]
    if dup: fatal.append(f'{len(dup)} molecule_id repetidos (el scorer lo rechaza): {dup[:5]}')
    for r in rows:
        if r['molecule_id'] is None or r['smiles'] is None:
            fatal.append('hay nulos en molecule_id o smiles (el scorer lo rechaza)'); break

    if a.sample:
        want = {r['molecule_id'] for r in csv.DictReader(open(a.sample, newline='', encoding='utf-8'))}
        falta = want - set(ids)
        sobra = set(ids) - want
        if falta:
            fatal.append(f'FALTAN {len(falta)} molecule_id del sample_submission: cada uno cuenta CERO '
                         f'y Kaggle no avisa. Ejemplos: {sorted(falta)[:5]}')
        if sobra:
            aviso.append(f'{len(sobra)} molecule_id que no estan en el sample (el scorer solo los imprime)')

    n_vacias = n_dup_clave = n_ilegibles = n_multi = n_espacio = 0
    cortas = 0
    peor = []
    for r in rows:
        campos = [c.strip() for c in str(r['smiles']).split(';')]
        cands = [c for c in campos if c]
        if not cands:
            fatal.append(f'fila {r["molecule_id"]}: lista vacia, el scorer lanza ParticipantVisibleError '
                         f'y TUMBA EL ENVIO ENTERO')
            continue
        if len(cands) > a.max_rank:
            fatal.append(f'fila {r["molecule_id"]}: {len(cands)} candidatos > {a.max_rank}')
        if len(campos) > len(cands): n_vacias += 1
        if len(cands) < a.max_rank: cortas += 1
        vistos, muertos = set(), []
        for pos, c in enumerate(cands, 1):
            if any(ch.isspace() for ch in c):
                n_espacio += 1
                muertos.append((pos, 'espacio interno: RDKit leeria lo que sigue como nombre'))
            if '.' in c:
                n_multi += 1
                muertos.append((pos, 'varios componentes (sal/hidrato): fallo garantizado'))
            k = metric_key(c)
            if k is None:
                n_ilegibles += 1; muertos.append((pos, 'RDKit no la puede leer'))
            elif k in vistos:
                n_dup_clave += 1; muertos.append((pos, 'duplicado bajo la clave de la metrica'))
            else:
                vistos.add(k)
        if muertos: peor.append((len(muertos), r['molecule_id'], muertos[:3]))

    if n_multi: aviso.append(f'{n_multi} candidatas con varios componentes (sal o hidrato): fallo seguro, pasar por fragmento mayor')
    if n_ilegibles: aviso.append(f'{n_ilegibles} candidatas que RDKit no puede leer: puesto desperdiciado')
    if n_dup_clave: aviso.append(f'{n_dup_clave} candidatas duplicadas bajo la clave de la metrica: puesto desperdiciado')
    if n_espacio: aviso.append(f'{n_espacio} candidatas con espacio interno')
    if cortas: aviso.append(f'{cortas} filas con menos de {a.max_rank} candidatos (hay hueco para rellenar)')
    if n_vacias: aviso.append(f'{n_vacias} filas con entradas vacias (el scorer las descarta ANTES de comprobar el tope: es valido)')

    print(f'\nfilas: {len(rows)}')
    for f in fatal: print('FATAL:', f)
    for v in aviso: print('AVISO:', v)
    if peor:
        peor.sort(reverse=True)
        print('\nfilas con mas puestos muertos:')
        for n, mid, ej in peor[:10]:
            print(f'  {mid}: {n} muertos ->', '; '.join(f'puesto {p}: {m}' for p, m in ej))
    print('\nOK' if not fatal else '\nNO ENVIAR')
    return 1 if fatal else 0

if __name__ == '__main__':
    sys.exit(main())
