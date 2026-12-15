"""Build IDEAS_100.md (Spanish): 121 sources (A-E literature triage + F ideas of 3-dic), base idea, hypothesis, assigned test, bench result and decision."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import triage  # noqa: E402

GROUP = {'W1': 'señal CPU (ola 1)', 'W1R': 'variante de ranker', 'TR': 'transductiva', 'W2': 'señal CPU (ola 2)', 'W3': 'señal CPU (ola 3)',
         'GPU': 'GPU / modelo directo', 'DUP': 'duplicada', 'PROC': 'proceso', 'NA': 'no aplica'}


# signals implemented after the triage (triage.py keeps the original assignment)
EXTRA_SIGS = {
    'A05': ['w2_a05_form', 'w2_a05_tan', 'w2_a05_tanx', 'w2_ana_tan'], 'A09': ['s2v_tan', 's2v_max'],
    'A13': ['bt_llr', 'bt_nb', 'bt_nbmax', 'bt_prec'], 'B17': ['w2_b17_tan'], 'B18': ['bt_both', 'bt_major'],
    'B01': ['B01_selftrain_P'], 'C09': ['C09_duo'], 'C13': ['C13_quality'], 'C14': ['C14_driftdrop'],
    'C15': ['C15_advweight'], 'D17': ['C15_advweight'], 'C21': ['C21_listwise'], 'C22': ['tr_c22'], 'D22': ['w2_pu'],
    'E01': ['w2_cl', 'w2_cl_g'], 'E02': ['w2_fa', 'w2_fa_ion', 'w2_fa_g', 'w2_fa_ion_g'], 'E03': ['w2_acid', 'w2_basic'],
    'E04': ['w2_nh4', 'w2_nh4_g'], 'E05': ['w2_na', 'w2_na_g', 'w2_chel'], 'E12': ['fl_rda', 'fl_rda0'], 'E13': ['fl_glyc'],
    'E24': ['w2_env_min', 'w2_env_mean', 'w2_env_rare'],
    'F01': ['x95', 'xiso', 'xP', 'null'],
}


def short_source(s):
    s = s.split(' (read:')[0]
    parts = [p.strip() for p in s.split(';')]
    url = next((p.split()[0] for p in parts if p.startswith('http')), '')   # drop trailing reading notes
    title = parts[0] if parts else s
    who = parts[1] if len(parts) > 1 else ''
    year = next((p for p in parts[2:] if any(ch.isdigit() for ch in p) and not p.startswith('http')), '')
    t = title if len(title) < 90 else title[:87] + '...'
    return f'[{t}]({url}) — {who}; {year}'.strip('; ') if url else f'{t} — {who}; {year}'


def _long(g):
    d = {}
    for r in g.itertuples():
        k = r.panel + (r.scenario if isinstance(r.scenario, str) else '')
        d[k] = r.delta; d[k + '_lo'] = r.lo; d[k + '_hi'] = r.hi; d[k + '_rl'] = f'{r.rescues}/{r.losses}'
    return d


def load_results():
    res = {}
    for f in sorted((HERE / 'results' / 'wave1').glob('*.csv')):
        t = pd.read_csv(f)
        if f.name.startswith('featadd_'):
            summ = f.parent / f.name.replace('featadd_', '')
            rd = summ.exists() and (pd.read_csv(summ, usecols=['view']).view == 'ISO+r').any()
            for name, g in t.groupby('name'):
                res[('FAr' if rd else 'FA', name)] = _long(g)
            continue
        for _, r in t.iterrows():
            n = r['name']
            if n.split('_', 1)[0] in ('ISO', 'ISO+', 'ISO+r', 'TOP'):
                n = n.split('_', 1)[1]
            if f.stem == 'bt_misc_flav' and n.startswith('fl_'):
                continue        # polarity bug; the valid rerun is flav.csv
            res[(r['view'], n)] = r.to_dict()
    f = HERE / 'results' / 'rankers' / 'rankers.json'
    if f.exists():
        for name, recs in json.load(open(f)).items():
            d = {x['panel'] + x['scenario']: x for x in recs}
            res[('RANK', name)] = d
    f = HERE / 'results' / 'trans' / 'summary.csv'
    if f.exists():
        t = pd.read_csv(f)
        for _, r in t.iterrows():
            res[(f"{r['scenario']}-{r['view']}", r['name'])] = r.to_dict()
    for f in sorted((HERE / 'results' / 'rankblend').glob('rankblend_*.csv')):
        t = pd.read_csv(f)
        for (view, name, keep), g in t.groupby(['view', 'name', 'keep']):
            res[(f'RB-{view}-k{keep}', name)] = _long(g)
    f = HERE / 'results' / 'bundle' / 'bundle.csv'
    if f.exists():
        t = pd.read_csv(f)
        for (mode, name), g in t.groupby(['mode', 'name']):
            res[(f'BUNDLE-{mode}', name)] = _long(g)
    f = HERE / 'results' / 'knn_robust' / 'robust.csv'
    if f.exists():
        t = pd.read_csv(f)
        for (view, name), g in t.groupby(['view', 'name']):
            res[(f'KR-{view}', name)] = _long(g)
    f = HERE / 'results' / 'seen_gate' / 'seen_gate.csv'
    if f.exists():
        t = pd.read_csv(f)
        g = t[(t.sim == 'class1_simulation_boost0') & (t.gate == 'gate_lib_max')]
        if len(g):
            d = _long(g); d['net'] = float(g.net.iloc[0])
            res[('SEEN', 'mx_seen')] = d
    return res


def _cells(r, keys=('PS2', 'F1S2', 'F2S2')):
    out = []
    for k in keys:
        if k in r and pd.notna(r.get(k)) and pd.notna(r.get(k + '_lo')):
            lab = {'PS2': 'P', 'PS1': 'P-S1', 'F1S2': 'F1', 'F2S2': 'F2', 'F2S1': 'F2-S1', 'ALL': 'todo'}.get(k, k)
            out.append(f"{lab} {r[k]:+.4f} [{r[k + '_lo']:+.4f},{r[k + '_hi']:+.4f}]")
    return '; '.join(out)


def fmt_signal(res, sig):
    out = []
    for view in ['ISO', 'ISO+r', 'ISO+', 'TOP']:
        r = res.get((view, sig))
        if r is None:
            continue
        keys = ('PS2', 'F1S2', 'F2S2') if view != 'TOP' else ('PS2', 'PS1', 'F2S2')
        lab = 'ISO+ (contaminada)' if view == 'ISO+' else view
        out.append(f"{lab}: AUC mismaFórm {r['sf_auc']:.3f}; " + _cells(r, keys))
    r = res.get(('FAr', sig))
    if r is not None:
        out.append('rasgo ISO+r: ' + _cells(r, ('PS2', 'F1S2', 'F2S2', 'ALL')))
    r = res.get(('FA', sig))
    if r is not None:
        out.append('rasgo ISO+ (contaminada): ' + _cells(r, ('PS2', 'F1S2', 'F2S2', 'ALL')))
    r = res.get(('RANK', sig))
    if r is not None:
        out.append('ISO ranker: ' + '; '.join(f"{k[:-2] if k != 'PS2' else 'P'} {r[k]['delta']:+.4f} [{r[k]['lo']:+.4f},{r[k]['hi']:+.4f}]"
                                            for k in ['PS2', 'F1S2', 'F2S2'] if k in r))
    for key in ['RB-ISO+r-k0', 'RB-ISO+r-k2']:
        r = res.get((key, sig))
        if r is not None:
            out.append(f"capa por rango {key[3:]}: " + _cells(r, ('PS2', 'F2S2')))
    for key, lab in [('BUNDLE-feat', 'como rasgos de la base ISO+r'), ('BUNDLE-zmean', 'como una mezcla z'),
                     ('KR-ISO+r', 'robustez K01 en ISO+r')]:
        r = res.get((key, sig))
        if r is not None:
            out.append(f'{lab}: ' + _cells(r, ('PS2', 'F1S2', 'F2S2', 'ALL')))
    r = res.get(('SEEN', sig))
    if r is not None:
        out.append(f"simulación clase 1 con compuerta: {_cells(r, ('PS2', 'PS1'))}; LB esperado {r['net']:+.4f}")
    for scen in ['SX', 'S2']:
        for view in ['TOP', 'ISO']:
            r = res.get((f'{scen}-{view}', sig))
            if r is not None:
                out.append(f"P-{scen} {view}: {r['delta']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}] r/p {r['rescues']}/{r['losses']}")
    return ' · '.join(out)


def main():
    cat = json.load(open(HERE / 'ideas_catalog.json', encoding='utf-8'))
    res = load_results()
    dec = json.load(open(HERE / 'decisions.json', encoding='utf-8')) if (HERE / 'decisions.json').exists() else {}
    lines = [f'# {len(cat)} fuentes: idea base, hipótesis, prueba y decisión (sigbench_20261202)', '',
             'Generado por `make_catalog.py`; detalle de cada fuente (en inglés) en `research/sigbench_20261202/research_[A-F].md`.',
             'Vistas del banco: ISO = isómeros de la fórmula verdadera, clase 2 simulada, sin rasgos de librería; ISO+r = ISO con el',
             're-puntuador de fragmentos público (FR 3-25) y el NP_Score de RDKit en la base. ISO+ (contaminada) usaba el NP-likeness',
             'del pool, que falta en todas las respuestas (fuga corregida el 3-dic). Δ = cambio de MRR@25 con IC95 por bootstrap',
             'emparejado (λ elegido con validación cruzada anidada en F; P usa el λ de todo F). P = 250 productos naturales Enveda.', '']
    for dom, title in [('A', 'A. Literatura de identificación por MS/MS'), ('B', 'B. Proteómica y otras ómicas'),
                       ('C', 'C. Competencias de Kaggle y afines'), ('D', 'D. Aprendizaje para rankear y fusión'),
                       ('E', 'E. Química, bioquímica de productos naturales y física de iones'),
                       ('F', 'F. Ideas nuevas de la ronda del 3-dic (transferencia desde vecinos de biblioteca)')]:
        lines += [f'## {title}', '', '| ID | Fuente | Idea base | Hipótesis | Prueba | Resultado | Decisión |', '|---|---|---|---|---|---|---|']
        for r in [x for x in cat if x['id'].startswith(dom)]:
            g, idea, hyp, sigs = triage.T[r['id']]
            sigs = list(sigs) + [x for x in EXTRA_SIGS.get(r['id'], []) if x not in sigs]
            result = ' / '.join(x for x in (fmt_signal(res, s) for s in sigs) if x) or '—'
            d = dec.get(r['id'], {'pendiente': 'pendiente'}) if isinstance(dec.get(r['id']), dict) else dec.get(r['id'], 'pendiente')
            test = GROUP[g] + (f" (`{'`, `'.join(sigs)}`)" if sigs else '')
            lines.append(f"| {r['id']} | {short_source(r['source'])} | {idea} | {hyp} | {test} | {result} | {d} |")
        lines.append('')
    (HERE / 'IDEAS_100.md').write_text('\n'.join(lines), encoding='utf-8')
    print('IDEAS_100.md written', len(cat))


if __name__ == '__main__':
    main()
