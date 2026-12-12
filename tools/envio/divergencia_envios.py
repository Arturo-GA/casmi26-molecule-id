#!/usr/bin/env python3
"""En cuantas moleculas difieren dos submission.csv (ronda 37, F-1).

Compara bajo la CLAVE DE LA METRICA, no por texto: dos SMILES distintas de la misma molecula no
son una diferencia. Informa la divergencia en cabeza (primera candidata), en el top-3, en el
top-25 como conjunto, y el solapamiento medio de las listas.

    python divergencia_envios.py A.csv B.csv
"""
import sys, csv, argparse, statistics

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('a'); ap.add_argument('b')
    args = ap.parse_args()
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    taut = rdMolStandardize.TautomerEnumerator()
    print(f'rdkit {Chem.rdBase.rdkitVersion} (el scorer fija 2026.03.3)')
    cache = {}
    def key(s):
        if s not in cache:
            try:
                m = Chem.MolFromSmiles(s)
                if m is None: cache[s] = None
                else:
                    Chem.RemoveStereochemistry(m)
                    cache[s] = Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
            except (ValueError, RuntimeError, TypeError):
                cache[s] = None
        return cache[s]

    def load(p):
        out = {}
        for r in csv.DictReader(open(p, newline='', encoding='utf-8')):
            cands = [c.strip() for c in str(r['smiles']).split(';')]
            out[r['molecule_id']] = [c for c in cands if c]
        return out

    A, B = load(args.a), load(args.b)
    comunes = sorted(set(A) & set(B))
    solo_a, solo_b = set(A) - set(B), set(B) - set(A)
    if solo_a or solo_b:
        print(f'AVISO: {len(solo_a)} ids solo en A, {len(solo_b)} solo en B')

    d1 = d3 = d25 = 0
    solapes = []
    for mid in comunes:
        ka = [key(c) for c in A[mid]]
        kb = [key(c) for c in B[mid]]
        if (ka[:1] or [None]) != (kb[:1] or [None]): d1 += 1
        if ka[:3] != kb[:3]: d3 += 1
        sa, sb = {k for k in ka if k}, {k for k in kb if k}
        if sa != sb: d25 += 1
        if sa or sb:
            solapes.append(len(sa & sb) / max(1, len(sa | sb)))

    n = len(comunes)
    print(f'\nmoleculas comparadas: {n}')
    print(f'difieren en la PRIMERA candidata : {d1:5d}  ({100*d1/max(1,n):5.1f} %)')
    print(f'difieren en el top-3 (en orden)  : {d3:5d}  ({100*d3/max(1,n):5.1f} %)')
    print(f'difieren en el conjunto top-25   : {d25:5d}  ({100*d25/max(1,n):5.1f} %)')
    if solapes:
        print(f'solapamiento medio de las listas : {statistics.mean(solapes):.3f} (Jaccard)')
    print('\nLectura (ronda 37): la ganancia de tener dos finales crece con el numero de moleculas')
    print('en que difieren, pero solo si los dos son igual de buenos. Dos finales identicos valen 0.')

if __name__ == '__main__':
    sys.exit(main())
