"""Render the already evaluated R71 review as a self-contained Spanish report."""
import argparse
import base64
import hashlib
import json
from collections import Counter
from functools import lru_cache
from html import escape
from pathlib import Path
from urllib.parse import unquote, urlsplit

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


ROOT = Path(__file__).resolve().parent
ROLES = {
    'final_candidate': 'Candidata de la lista final',
    'generated_candidate': 'Estructura generada',
    'analogue_parent_seed': 'Semilla para generar análogos',
}


def h(value):
    return escape(str(value), quote=True)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def plain(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, indent=2)
    return str(value)


def paragraphs(value):
    if not value:
        return ''
    if isinstance(value, list):
        return '<ul>' + ''.join(f'<li>{h(plain(item))}</li>' for item in value) + '</ul>'
    return '<p>' + h(plain(value)) + '</p>'


def section(title, value):
    return f'<h4>{h(title)}</h4>{paragraphs(value)}' if value else ''


def source_link(url, label=None):
    if not isinstance(url, str):
        return ''
    parsed = urlsplit(url)
    if parsed.scheme not in {'http', 'https'} or not parsed.hostname:
        return ''
    return f'<a href="{h(url)}" target="_blank" rel="noopener noreferrer">{h(label or parsed.hostname)}</a>'


def source_list(entries):
    sources = []
    for item in entries or []:
        if isinstance(item, str):
            item = {'url': item}
        if not isinstance(item, dict):
            continue
        link = source_link(item.get('url'), item.get('title'))
        if link:
            detail = item.get('used_for') or item.get('note') or item.get('description')
            sources.append('<li>' + link + (f' · {h(plain(detail))}' if detail else '') + '</li>')
    return '<ul class="sources">' + ''.join(sources) + '</ul>' if sources else ''


def role_text(values):
    return ' · '.join(ROLES.get(value, value) for value in (values or []))


@lru_cache(maxsize=256)
def structure_image(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError('RDKit could not draw an exported SMILES')
    drawer = rdMolDraw2D.MolDraw2DSVG(275, 182)
    options = drawer.drawOptions()
    options.padding = .07
    options.bondLineWidth = 1.65
    drawer.DrawMolecule(molecule)
    drawer.FinishDrawing()
    return base64.b64encode(drawer.GetDrawingText().encode('utf-8')).decode('ascii')


def rank_text(value, limit):
    return f'Puesto {value}' if value is not None else f'Fuera de las {limit}'


def recorded_name_sources(candidate_id, sources):
    if not candidate_id:
        return []
    found = []
    for source in sources or []:
        if not isinstance(source, dict) or candidate_id not in (source.get('packet_matches') or []):
            continue
        url = source.get('url', '')
        parsed = urlsplit(url)
        marker = '/compound/name/'
        if parsed.hostname == 'pubchem.ncbi.nlm.nih.gov' and marker in parsed.path:
            name = unquote(parsed.path.split(marker, 1)[1].split('/', 1)[0])
            if name:
                found.append((name, url))
    return found


def molecule_card(data, reference=False, prior_sources=None):
    record = data.get('choice_record') or {}
    if not isinstance(record, dict):
        record = {}
    label = 'Referencia revelada' if reference else f'Elección {data["rank"]}'
    cid = data.get('true_candidate_id_in_packet') if reference else data.get('matching_packet_candidate_id')
    candidate = cid or 'Fuera del catálogo del caso'
    name = data.get('true_name') if reference else record.get('name')
    linked_names = [] if reference else recorded_name_sources(cid, prior_sources)
    smiles = data['true_smiles'] if reference else data['smiles']
    formula = data['true_formula'] if reference else data['formula']
    roles = role_text(data.get('truth_roles_in_packet') if reference else data.get('packet_roles'))
    extra = ''
    if reference:
        origin = data.get('name_origin')
        if origin == 'PubChem_metric_match':
            name_note = 'Nombre de PubChem asociado por la identidad usada en la métrica.'
            if any(v.get('same_full_inchikey_as_reference') for v in data.get('name_evidence', [])):
                name_note = 'Nombre de PubChem con coincidencia de InChIKey completo.'
            extra += paragraphs(name_note)
        elif origin == 'R69_reference':
            extra += paragraphs('Nombre consignado en la referencia.')
    else:
        if data['official_metric_match']:
            verdict = 'Coincide en la métrica oficial'
            style = 'match'
        elif data['same_formula']:
            verdict = 'Misma fórmula, estructura distinta'
            style = 'partial'
        else:
            verdict = 'Fórmula distinta de la referencia'
            style = 'miss'
        extra += f'<p class="verdict {style}">{h(verdict)}</p>'
        for linked_name, url in linked_names:
            extra += '<p>Nombre vinculado en la ficha previa: ' + source_link(url, linked_name) + '</p>'
        if record.get('provenance'):
            extra += paragraphs(record['provenance'])
        if record.get('cid'):
            pubchem_cid = str(record['cid'])
            if pubchem_cid.isdecimal():
                extra += '<p>' + source_link('https://pubchem.ncbi.nlm.nih.gov/compound/' + pubchem_cid,
                                             'PubChem CID ' + pubchem_cid) + '</p>'
        if record.get('mass_error_ppm') is not None:
            ppm = record['mass_error_ppm']
            formatted = f'{ppm:.2f}'.replace('.', ',') if isinstance(ppm, (float, int)) else str(ppm)
            extra += f'<p>Error de masa consignado: {h(formatted)} ppm</p>'

    image = structure_image(smiles)
    alt = h(f'{label}. {name or candidate}. Fórmula {formula}. El SMILES está disponible a continuación.')
    card_class = 'reference molecule' if reference else 'molecule'
    return (
        f'<article class="{card_class}"><div class="mol-heading">{h(label)}</div>'
        f'<div class="drawing"><img loading="lazy" width="275" height="182" alt="{alt}" '
        f'src="data:image/svg+xml;base64,{image}"></div>'
        f'<h5>{h(name or candidate)}</h5><p class="formula">{h(formula)}</p>'
        + (f'<p>{h(candidate)}</p>' if name else '')
        + (f'<p>{h(roles)}</p>' if roles else '') + extra
        + f'<details class="smiles"><summary>Ver SMILES</summary><code>{h(smiles)}</code></details></article>'
    )


def case_card(row, prior, post, offline):
    case = row['case_id']
    case_class = 'correct' if row['review_top1'] else ('topthree' if row['review_top3'] else 'unresolved')
    base_position = rank_text(row['baseline_rank25'], 25)
    choice_position = rank_text(row['review_rank3'], 3)
    title = post.get('nombre_corto') or row.get('true_name') or row['true_formula']
    before = section('Hipótesis', prior.get('hypothesis'))
    before += section('Elección razonada', prior.get('decision_summary'))
    before += section('Observaciones del espectro', prior.get('observed_evidence'))
    before += section('Qué distinguía a las candidatas', prior.get('discriminating_vs_shared'))
    before += section('Alternativas descartadas', prior.get('alternatives_rejected'))
    before += section('Información que se echó en falta', prior.get('missing_information'))
    before += section('Confianza declarada', prior.get('confidence'))
    before += section('Alcance de las observaciones', prior.get('observations_scope'))
    before += section('Tolerancia de masa utilizada', prior.get('mass_tolerance'))
    for choice in row['choices']:
        chosen = choice.get('choice_record') or {}
        if isinstance(chosen, dict) and (chosen.get('reason') or chosen.get('evidence')):
            before += f'<h4>Argumento para la elección {h(choice["rank"])}</h4>'
            before += paragraphs(chosen.get('reason')) + paragraphs(chosen.get('evidence'))
    source_html = source_list(prior.get('external_sources') or prior.get('sources'))
    if source_html:
        before += '<h4>Fuentes consultadas antes de la elección</h4>' + source_html
    before += ('<details class="raw"><summary>Registro previo completo</summary><pre>'
               + h(json.dumps(prior, ensure_ascii=False, indent=2)) + '</pre></details>')
    names = []
    for entry in row.get('name_evidence', []):
        url = entry.get('url')
        if url and all(item['url'] != url for item in names):
            names.append({'url': url, 'title': 'PubChem · ' + str(entry.get('name', 'ficha estructural'))})
    post_section = (section('Identidad de referencia', post.get('identidad'))
                    + section('Qué explicó la evidencia química', post.get('pista'))
                    + section('Qué dato faltó para decidir', post.get('limite')))
    if names:
        post_section += '<h4>Fuente del nombre de referencia</h4>' + source_list(names)
    if post.get('fuente_posterior'):
        post_section += '<p>' + source_link(post['fuente_posterior'], 'Identidad consultada después del cruce') + '</p>'
    if offline:
        outcome = {'hit': 'Coincidió', 'wrong': 'Eligió otra estructura', 'abstain': 'Se abstuvo'}[offline['status']]
        detail = (' · ' + h(offline['name'])) if offline.get('name') else ''
        post_section += '<h4>Prueba con fichas sin conexión</h4><p><strong>' + outcome + '</strong>' + detail + '</p>'
        post_section += paragraphs(offline.get('observed'))
    molecules = molecule_card(row, reference=True) + ''.join(
        molecule_card(c, prior_sources=prior.get('external_sources')) for c in row['choices'])
    empty = '<p>La ficha dejó las elecciones sin ordenar.</p>' if not row['choices'] else ''
    return (
        f'<details id="{h(case)}" class="case {case_class}"><summary><span class="case-id">{h(case)}</span>'
        f'<span class="case-name">{h(title)}</span><span class="case-ranks">'
        f'<span>Base: {h(base_position.lower())}</span><span>Revisión: {h(choice_position.lower())}</span>'
        '</span></summary><div class="content">'
        f'<h3>Referencia y {len(row["choices"])} elecciones previas</h3>{empty}<div class="molecules">{molecules}</div>'
        f'<section class="post"><h3>Diagnóstico después de revelar la respuesta</h3>{post_section}</section>'
        f'<details class="prior"><summary>Leer el análisis individual anterior a la revelación</summary>{before}</details>'
        '</div></details>'
    )


STYLE = """
:root{--ink:#18362e;--muted:#4b6258;--page:#f6f5ed;--paper:#fffef9;--line:#c8d5c9;--green:#1d674d;--light:#e5f1e8;--sienna:#9e4a2d;--sand:#f9ecdf}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:16px}body{margin:0;font:16px/1.55 system-ui,Segoe UI,sans-serif;color:var(--ink);background:var(--page)}
main,header,footer{width:min(1150px,calc(100% - 40px));margin:auto}header{padding:34px 0 25px;border-bottom:1px solid var(--line)}
.eyebrow{letter-spacing:.08em;font-weight:700;color:var(--muted);font-size:.79rem}h1,h2,h3,h4,h5,p{margin:0}h1,h2{font-family:Georgia,serif;letter-spacing:-.035em;line-height:1.12}h1{font-size:clamp(2rem,5vw,3.7rem);max-width:850px;margin:.35rem 0 .7rem}h2{font-size:clamp(1.55rem,3vw,2.35rem);margin:2rem 0 .55rem}h3{font-size:1.06rem}h4{font-size:.95rem;margin:.8rem 0 .15rem}
p+p{margin-top:.45rem}.intro,.group-intro{max-width:81ch;color:var(--muted)}a{color:#075e63;text-underline-offset:3px;overflow-wrap:anywhere}a:focus-visible,button:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid #b46d13;outline-offset:3px}
.numbers{display:flex;flex-wrap:wrap;gap:10px;margin:1rem 0}.numbers>div{flex:1 1 155px;background:var(--paper);border:1px solid var(--line);padding:.65rem .85rem;border-radius:8px}.numbers b{font-size:1.5rem;display:block}.numbers span,.small{font-size:.88rem;color:var(--muted)}
.toolbar{display:flex;align-items:center;gap:.65rem 1.15rem;flex-wrap:wrap;margin:1rem 0}.toolbar a,.toolbar label,.toolbar button{font-size:.9rem;font-weight:600}.toolbar select,button{font:inherit;background:var(--paper);border:1px solid var(--line);border-radius:5px;padding:.36rem .55rem;color:var(--ink)}
.group-intro{margin-bottom:1rem}.case{border:1px solid var(--line);border-left:4px solid #88978c;background:var(--paper);border-radius:8px;margin:.55rem 0;overflow:hidden}.case.correct{border-left-color:var(--green)}.case.topthree{border-left-color:#ae781b}
summary{cursor:pointer}.case>summary{list-style:none;display:grid;grid-template-columns:3.4rem 1fr auto;gap:.65rem;align-items:center;padding:.82rem .95rem}.case>summary::-webkit-details-marker{display:none}.case>summary::after{content:'＋';color:var(--muted);grid-column:4;grid-row:1;font-size:1.05rem}.case[open]>summary::after{content:'−'}.case[open]>summary{border-bottom:1px solid var(--line)}
.case-id{font-family:ui-monospace,monospace;font-weight:700;color:var(--muted)}.case-name{font-weight:650;overflow-wrap:anywhere}.case-ranks{display:flex;gap:.35rem .85rem;flex-wrap:wrap;color:var(--muted);font-size:.85rem}.content{padding:1rem}
.molecules{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.65rem;margin:.6rem 0 1.1rem}.molecule{border:1px solid var(--line);border-radius:6px;padding:.65rem;background:white;min-width:0}.molecule.reference{border-top:3px solid var(--green)}.mol-heading{font-size:.83rem;font-weight:700;color:var(--muted)}.drawing{aspect-ratio:275/182}.drawing img{display:block;width:100%;height:auto}.molecule h5{font-size:.96rem;overflow-wrap:anywhere}.molecule p{font-size:.82rem;margin:.25rem 0;overflow-wrap:anywhere}.formula{font-variant-numeric:tabular-nums;font-weight:650}.verdict{font-weight:700}.match{color:var(--green)}.partial{color:#845918}.miss{color:var(--sienna)}.smiles{margin-top:.45rem;font-size:.8rem}.smiles code{display:block;overflow-wrap:anywhere;padding-top:.25rem}
.post{padding:.85rem 1rem;background:var(--light);border-radius:6px;margin:.85rem 0}.post h4{color:#245740}.prior{border-top:1px solid var(--line);padding:.65rem .15rem .1rem}.prior>summary,.raw>summary{font-weight:650}.raw{margin:.8rem 0}.raw pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f4ed;padding:.8rem;max-height:36rem;overflow:auto}.prior ul,.post ul{padding-left:1.25rem;margin:.15rem 0 .6rem}.sources li{overflow-wrap:anywhere}.score-note{margin:1.1rem 0;background:var(--sand);padding:.8rem 1rem;border-radius:6px}.bottom{padding:2rem 0;color:var(--muted)}
@media(max-width:850px){.molecules{grid-template-columns:repeat(2,minmax(0,1fr))}.case>summary{grid-template-columns:3rem 1fr 1.4rem}.case>summary::after{grid-column:3;grid-row:1/3}.case-ranks{grid-column:2;grid-row:2}}
@media(max-width:500px){main,header,footer{width:calc(100% - 24px)}header{padding:22px 0 16px}.content{padding:.65rem}.case>summary{gap:.2rem .3rem;padding:.7rem .5rem}.numbers>div{flex-basis:43%;padding:.5rem .6rem}.molecules{gap:.35rem}.molecule{padding:.4rem}.post{padding:.7rem}.toolbar{gap:.5rem .9rem}.case-ranks{font-size:.79rem}.case-id{font-size:.85rem}.drawing{min-height:72px}}
@media print{body{background:white}.toolbar,.bottom{display:none}.case{break-inside:avoid}.case>summary{font-size:.85rem}}
"""


def render(rows, reviews, postmortem, offline):
    by_case = {row['case_id'] for row in rows}
    if by_case != set(reviews) or len(by_case) != len(rows):
        raise ValueError('Coverage differs between evaluated cases and prior reviews')
    if offline and by_case != set(offline['cases']):
        raise ValueError('The offline score does not cover the same cases')
    failures = [row for row in rows if not row['baseline_top1']]
    correct = [row for row in rows if row['baseline_top1']]
    if {row['case_id'] for row in failures} - set(postmortem['cases']):
        raise ValueError('A baseline error has no case-specific postmortem')
    counts = Counter({field: sum(bool(row[field]) for row in rows) for field in
                      ('baseline_top1', 'review_top1', 'baseline_top3', 'review_top3')})
    numbers = ''.join(f'<div><b>{counts[key]}/{len(rows)}</b><span>{label}</span></div>' for key, label in [
        ('baseline_top1', 'Base · primera opción'), ('review_top1', 'Revisión · primera elección'),
        ('baseline_top3', 'Base · primeras tres'), ('review_top3', 'Revisión · primeras tres')])
    comparison = (f'En los {len(failures)} fallos de primera posición, la revisión acertó '
                  f'{sum(r["review_top1"] for r in failures)} a la primera y '
                  f'{sum(r["review_top3"] for r in failures)} entre tres elecciones. '
                  f'De los {len(correct)} aciertos originales, conservó '
                  f'{sum(r["review_top1"] for r in correct)} en primera posición.')
    jump = ''.join(f'<option value="{h(row["case_id"])}">{h(row["case_id"])}</option>' for row in rows)
    offline_note = ''
    if offline:
        offline_note = (f'<section class="score-note"><h3>Prueba con {h(offline["card_count"])} fichas sin conexión</h3>'
                        f'<p>Sobre {h(offline["tested"])} moléculas, las fichas emitieron {h(offline["issued"])} '
                        f'identificaciones y acertaron {h(offline["correct"])}. De esos aciertos, '
                        f'{h(offline["original_errors_correct"])} correspondieron a fallos de primera posición de la base.</p></section>')
    def group(title, anchor, intro, items):
        cases = ''.join(case_card(row, reviews[row['case_id']], postmortem['cases'].get(row['case_id'], {}),
                                  offline['cases'][row['case_id']] if offline else None) for row in items)
        return f'<section id="{anchor}"><h2>{len(items)} {title}</h2><p class="group-intro">{h(intro)}</p>{cases}</section>'
    groups = group('fallos de la base en primera posición', 'fallos',
                   'Abre un caso para ver la referencia, las estructuras elegidas y las observaciones espectrales.', failures)
    groups += group('aciertos de la base en primera posición', 'aciertos',
                    'Aquí la base ya identificaba la molécula. Cada ficha muestra si la revisión conservó esa elección.', correct)
    return f'''<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>CASMI R71 · Revisión química de 40 moléculas</title><style>{STYLE}</style></head>
<body><header id="inicio"><div class="eyebrow">CASMI 2026 · REVISIÓN R71</div><h1>¿Qué permitió reconocer las moléculas que falló la base?</h1>
<p class="intro">Se registraron hasta tres elecciones por molécula antes de revelar la referencia. Los resultados corresponden a las {len(rows)} moléculas del panel R69 y a su comparación con la base pública de 0,480.</p></header>
<main><div class="numbers">{numbers}</div><p>{h(comparison)}</p>{paragraphs(postmortem.get('summary'))}{offline_note}
<nav class="toolbar" aria-label="Navegación del informe"><a href="#fallos">Fallos de la base</a><a href="#aciertos">Aciertos de la base</a>
<label for="jump">Ir al caso <select id="jump"><option value="">Elegir…</option>{jump}</select></label>
<button type="button" id="expand">Abrir todos</button><button type="button" id="collapse">Cerrar todos</button></nav>
{groups}</main><footer class="bottom"><a href="#inicio">Volver al resumen</a></footer>
<script>
const allCases = Array.from(document.querySelectorAll('details.case'));
function go(id) {{ const section = document.getElementById(id); if (section && section.matches('details.case')) {{section.open=true;section.scrollIntoView();}} }}
document.getElementById('jump').addEventListener('change', e => {{if(e.target.value) {{location.hash=e.target.value;go(e.target.value);}}}});
document.getElementById('expand').addEventListener('click',()=>allCases.forEach(c=>c.open=true));
document.getElementById('collapse').addEventListener('click',()=>allCases.forEach(c=>c.open=false));
window.addEventListener('hashchange',()=>go(location.hash.slice(1)));if(location.hash)go(location.hash.slice(1));
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT, help='Directory containing the evaluated R71 artifacts')
    root = parser.parse_args().root.resolve()
    results = read(root / 'evaluation_v1/case_results.json')
    freeze_path = root / 'FREEZE.json'
    if hashlib.sha256(freeze_path.read_bytes()).hexdigest() != results['freeze_sha256']:
        raise ValueError('The evaluated result and decision freeze have different hashes')
    if results['phase'] != 'R71_post_reveal' or results['case_count'] != len(results['records']):
        raise ValueError('Expected complete post-reveal evaluation')
    reviews = {}
    for relative, digest in read(freeze_path)['choice_files'].items():
        path = (root / relative).resolve()
        if path.parent != root / 'reviews' or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Expected a matching frozen individual review')
        document = read(path)
        entries = document.get('records', document.get('cases')) if isinstance(document, dict) else document
        for record in entries:
            if record['case_id'] in reviews:
                raise ValueError('Case appears in two decision files')
            reviews[record['case_id']] = record
    postmortem = read(root / 'postmortem.json')
    offline_path = root / 'offline_score.json'
    offline = read(offline_path) if offline_path.exists() else None
    result = render(results['records'], reviews, postmortem, offline)
    target = root / 'INFORME.html'
    temp = root / 'INFORME.html.tmp'
    temp.write_text(result, encoding='utf-8', newline='\n')
    temp.replace(target)
    print(f'{target} · {len(results["records"])} casos · {target.stat().st_size:,} bytes')


if __name__ == '__main__':
    main()
