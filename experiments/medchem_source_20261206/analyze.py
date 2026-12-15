"""Lectura descriptiva posterior (NO estaba en el protocolo): que transformaciones y que padres producen los aciertos de
V_MC en el panel S y como se reparten por masa. Repite la busqueda solo para los objetivos con la respuesta en el top 25.

Uso: .venv\\Scripts\\python.exe -I experiments\\medchem_source_20261206\\analyze.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lib  # noqa: E402
import run  # noqa: E402


def hits_detail(panel='S', vocab='MC'):
    recs = [json.loads(l) for l in open(HERE / 'results' / f'per_target_{panel}.jsonl', encoding='utf-8')]
    qrows = {t['sid']: t['qrows'] for t in run.build_panels(600, False)[panel]}
    run.init_worker()
    tsi = run.G['ts']
    out = []
    for r in recs:
        if r[vocab]['rank'] is None or r[vocab]['rank'] > 25:
            continue
        sid = r['sid']
        row = tsi.loc[sid]
        keys = {k for k in (row.inchikey14, row.key, row.rawkey) if isinstance(k, str)}
        tgt = dict(sid=sid, mass=float(row.mass), keys=keys)
        # misma consulta que run.py: filas del panel reconstruidas con build_panels
        q = lib.ps_consensus(run.spectrum_rows(qrows[sid]))
        gen = []
        for name, d in lib.DELTAS[vocab].items():
            a, b = run.window(run.G['par_mass'], tgt['mass'] - d - run.TOL, tgt['mass'] - d + run.TOL)
            for psid in run.G['par_sid'][a:b]:
                if psid == sid:
                    continue
                prow = tsi.loc[psid]
                if prow.inchikey14 in keys or prow.key in keys or prow.rawkey in keys:
                    continue
                from rdkit import Chem
                mol = Chem.MolFromSmiles(prow.smiles)
                if mol is None:
                    continue
                if any(lib.raw_key(s) in keys for s in lib.apply_transform(mol, vocab, name)):
                    pc = run.parent_consensus(int(psid))
                    sc, n = lib.ps_modcos(q, pc) if (q is not None and pc is not None) else (0.0, 0)
                    gen.append(dict(transform=name, parent_sid=int(psid), parent_smiles=prow.smiles, score=round(sc, 3),
                                    matched=n, parent_e180=bool(int(prow.libmask) & run.E180_BIT)))
        out.append(dict(sid=sid, ik14=r['ik14'], smiles=row.smiles, mass=r['mass'], rank=r[vocab]['rank'],
                        rr=r[vocab]['rr'], size=r[vocab]['size'], generators=gen))
    return recs, out


def main():
    recs, det = hits_detail('S', 'MC')
    tf = Counter()
    for d in det:
        best = max(d['generators'], key=lambda g: g['score']) if d['generators'] else None
        if best:
            tf[best['transform']] += 1
    masses = np.array([r['mass'] for r in recs])
    hit_m = np.array([d['mass'] for d in det])
    summary = dict(n_hits_top25=len(det), by_transform=tf.most_common(),
                   rank1=sum(1 for d in det if d['rank'] == 1),
                   panel_mass_median=float(np.median(masses)), hit_mass_median=float(np.median(hit_m)) if len(hit_m) else None,
                   parent_e180_share=float(np.mean([max(d['generators'], key=lambda g: g['score'])['parent_e180']
                                                    for d in det if d['generators']])) if det else None)
    (HERE / 'results' / 'hits_detail_S_MC.json').write_text(json.dumps(dict(summary=summary, hits=det), indent=1),
                                                            encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
