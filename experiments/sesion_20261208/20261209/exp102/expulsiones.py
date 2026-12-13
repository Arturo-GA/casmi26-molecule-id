"""EXP102: que capa del linaje de A sustituye candidatas, y cuantas verdades expulsa del top-25.

Metodo: no leer codigo y creerselo, sino contar. Para cada instantanea del replay se mide (a) en
cuantas moleculas el CONJUNTO de candidatas difiere del de la base, y (b) cuantas verdades estan
dentro del top-25. Una capa que solo reordena no puede cambiar (b); una que sustituye, si.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / 'exp101'))
import p7  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8', errors='replace')
REPLAYS = {'A': R / 'exp100/out/w_base', 'B': R / 'exp100/out/w_nostrat'}
FIN = {'A': 'submission_arm1.csv', 'B': 'submission_arm1.csv'}


def lee(p):
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    return {m: s.split(';') for m, s in d.iloc[:, :2].values}


def main():
    lab = json.loads((R / 'exp100/pod2/labels607.json').read_text(encoding='utf-8'))
    for arm, W in REPLAYS.items():
        if not W.is_dir():
            print(f'{arm}: no existe {W}')
            continue
        snaps = sorted(W.glob('submission*.csv'))
        print(f'\n########## replay {arm}: {W.name}, {len(snaps)} instantaneas')
        fin = lee(W / FIN[arm])
        ms = [m for m in fin if m in lab]
        limpias = [m for m in ms if lab[m][1] != 'np250']

        def dentro(L, pob):
            return sum(1 for m in pob
                       if lab[m][0] in [p7.mk(s) for s in (L.get(m) or [])[:25]])

        base = lee(W / 'baseline_submission.csv') if (W / 'baseline_submission.csv').is_file() \
            else fin
        print(f'  {"instantanea":40s} {"conj!=base":>11s} {"verdad<=25 (607)":>17s} '
              f'{"verdad<=25 (357)":>17s}')
        filas = []
        for p in snaps:
            L = lee(p)
            if not set(ms) <= set(L):
                print(f'  {p.name:40s} {"(no cubre las 607)":>11s}')
                continue
            dif = sum(1 for m in ms
                      if set((L[m])[:25]) != set((base.get(m) or [])[:25]))
            d607, d357 = dentro(L, ms), dentro(L, limpias)
            filas.append((p.name, dif, d607, d357))
            print(f'  {p.name:40s} {dif:11d} {d607:17d} {d357:17d}')

        # el salto concreto que se pregunta
        for a, b in (('submission_pre_c2probe.csv', FIN[arm]),
                     ('submission_pre_overlay.csv', 'submission_pre_c2probe.csv'),
                     ('submission_pre_e160.csv', 'submission_pre_overlay.csv'),
                     ('submission_pre_neon17.csv', 'submission_pre_e160.csv')):
            pa, pb = W / a, W / b
            if not (pa.is_file() and pb.is_file()):
                continue
            A_, B_ = lee(pa), lee(pb)
            sale = ent = cambia = 0
            det = []
            for m in ms:
                ka = [p7.mk(s) for s in (A_.get(m) or [])[:25]]
                kb = [p7.mk(s) for s in (B_.get(m) or [])[:25]]
                if set(ka) != set(kb):
                    cambia += 1
                t = lab[m][0]
                if t in ka and t not in kb:
                    sale += 1
                    det.append(('SALE', m, lab[m][1], ka.index(t) + 1))
                if t not in ka and t in kb:
                    ent += 1
                    det.append(('ENTRA', m, lab[m][1], kb.index(t) + 1))
            print(f'\n  {a} -> {b}')
            print(f'    conjuntos cambiados {cambia} de {len(ms)} | '
                  f'verdades que SALEN del top-25 {sale} | que ENTRAN {ent}')
            for q, m, pan, r in det[:25]:
                print(f'      {q:5s} {m} [{pan}] puesto {r}')


if __name__ == '__main__':
    main()
