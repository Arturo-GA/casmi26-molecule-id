"""Join the sealed predictions to the historical labels and publish the per-case audit."""
from html import escape
import hashlib
import json
import re

from score import HERE, ROOT, R71, R74, O, matches, ion_masses, spec_features, key
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors as desc


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")


def position(order, truth):
    return order.index(truth) + 1 if truth in order else None


def success(rank, k):
    return rank is not None and rank <= k


def summarize(ranks, base):
    return dict(top1=sum(success(r,1) for r in ranks), top3=sum(success(r,3) for r in ranks),
                top25=sum(success(r,25) for r in ranks), mrr=sum(1/r for r in ranks if r)/len(ranks),
                gained3=sum(success(r,3) and not success(b,3) for r,b in zip(ranks,base)),
                lost3=sum(not success(r,3) and success(b,3) for r,b in zip(ranks,base)))


def pair_evidence(observations, true_smiles, wrong_smiles):
    """Post-reveal illustration, with both directions and shared contributions retained."""
    theory = [ion_masses(s,2) for s in (true_smiles,wrong_smiles)]
    strongest = {}
    for row in observations.itertuples():
        ce, _, mz, weights = spec_features(row)
        t,w = [matches(mz,v) if len(v)>1 else np.zeros(len(mz),bool) for v in theory]
        for label,mask in (("truth_only",t & ~w),("leader_only",w & ~t),("shared",t & w)):
            if mask.any():
                j = np.flatnonzero(mask)[weights[mask].argmax()]
                peak = dict(mz=float(mz[j]), intensity=float(weights[j]**2), ce=ce)
                if label not in strongest or peak["intensity"]>strongest[label]["intensity"]:
                    strongest[label]=peak
    return strongest


def as_text(x):
    if isinstance(x,list):
        return " ".join(as_text(v) for v in x)
    if isinstance(x,dict):
        return " ".join(as_text(v) for v in x.values())
    return str(x or "")


def form(smiles):
    return desc.CalcMolFormula(Chem.MolFromSmiles(smiles))


def evaluate():
    lock=load(O/"lock.json")
    for prefix, entries in [(ROOT,lock["inputs"]), (O,lock["outputs"])]:
        for name, hexdigest in entries.items():
            assert hashlib.sha256((prefix/name).read_bytes()).hexdigest()==hexdigest, name
    groups=load(R71/"evaluation_v1/case_results.json")
    assert groups["freeze_sha256"]==lock["inputs"][str((R71/"FREEZE.json").relative_to(ROOT))]
    truths={x["case_id"]:x for x in groups["records"]}
    pred=load(O/"locked_predictions.json")
    shuffles=load(O/"shuffles.json")
    vitals=load(O/"vitals.json")
    post=load(R71/"postmortem.json")["cases"]
    reviews={x["case_id"]:x for f in (R71/"reviews").glob("*choices.json") for x in load(f)["records"]}
    assert set(truths)==set(pred)==set(vitals)==set(reviews) and len(truths)==40
    q=pd.read_parquet(R74/"input/mass-spectra/test.parquet")
    controls=pd.read_csv(R74/"submission.csv",dtype=str).set_index("molecule_id").smiles
    cases={}
    for i in sorted(truths):
        truth,rankings,rv=truths[i],pred[i],reviews[i]
        tk,mid=truth["true_metric_key"],rankings["mid"]
        pos={name:position(order,tk) for name,order in rankings.items() if name!="mid"}
        assert pos["R71"]==truth["review_rank3"]
        hist=post.get(i,{})
        wrong=controls[mid].split(";")[0]
        assert key(wrong)==rankings["V589"][0] and key(truth["true_smiles"])==tk
        observation=q[q.molecule_id==mid]
        packet=load(R71/"packets"/(i+".json"))
        prior_leader=packet["baseline_top25_candidate_ids"][0]
        old=next(c for c in packet["candidates"] if c["candidate_id"]==prior_leader)
        cases[i]=dict(name=hist.get("nombre_corto") or truth["true_name"] or tk, formula=truth["true_formula"],
            true_key=tk, true_smiles=truth["true_smiles"], leader_key=key(wrong),leader_smiles=wrong,
            leader_formula=form(wrong), leader_matches_earlier=(key(old["smiles"])==key(wrong)),
            rank=pos, protected=vitals[i]["protected"], vitals=vitals[i], stratum=truth["stratum"],
            in_expanded=tk in shuffles[i+"_expanded"]["keys"], in_historical_packet=truth["truth_in_full_packet"],
            earlier_chemistry=rv["decision_summary"], earlier_observations=as_text(rv["observed_evidence"]),
            shared=rv["discriminating_vs_shared"], choices=truth["choices"], sources=rv["external_sources"],
            interpretation=hist.get("pista",""), limitation=hist.get("limite",""),
            contrasts=pair_evidence(observation,truth["true_smiles"],wrong) if pos["V589"]!=1 else {},
            spectra=[dict(energy=float(r.collision_energy_ev[0]),precursor=float(r.precursor_mz),
                          bpi=float(r.base_peak_intensity), products=len(r.ms2_mzs)) for r in
                     observation.sort_values("collision_energy_orig",key=lambda s:s.astype(float)).itertuples()])
    baseline=[c["rank"]["V589"] for c in cases.values()]
    table={name:summarize([c["rank"][name] for c in cases.values()],baseline) for name in cases["A01"]["rank"]}
    perm={}
    for tag in ("base","expanded"):
        allr=[]
        for i,c in cases.items():
            s=shuffles[i+"_"+tag]
            ix=s["keys"].index(c["true_key"]) if c["true_key"] in s["keys"] else -1
            allr.append([position(v,ix) for v in s["ranks"]])
        scores=[summarize(v,baseline) for v in zip(*allr)]
        real=table[tag+"_bpi"]
        perm[tag]=dict(actual_top3=real["top3"], median_random_top3=float(np.median([s["top3"] for s in scores])),
                       range_random_top3=[min(s["top3"] for s in scores),max(s["top3"] for s in scores)],
                       actual_mrr=real["mrr"], median_random_mrr=float(np.median([s["mrr"] for s in scores])),
                       random_meeting_actual_mrr=sum(s["mrr"]>=real["mrr"] for s in scores))
    save(HERE/"results.json",dict(metrics=table,energy_permutation=perm,cases=cases))
    return cases,table,perm


fields=[
 ("molecule_id","Agrupa espectros de una misma consulta.","Emparejar mediciones. Su valor no expresa composición ni rareza."),
 ("spectrum_id","Identifica una adquisición y se usa para el caché.","Trazabilidad y control de duplicados. El valor del identificador queda fuera del puntaje."),
 ("precursor_mz","El motor calcula masa neutra por aducto. ExtLib filtra por precursor.","Restringe masa y fórmulas. Isómeros de idéntica composición sobreviven juntos."),
 ("ms2_mzs","Picos para búsqueda en bibliotecas, simulación y redes neuronales.","Medir pérdidas y productos compartidos o exclusivos de cada par de isómeros."),
 ("ms2_normalized_intensities","Entran en las similitudes y la representación neuronal de los picos.","Comparar qué producto predomina al variar energía, aducto o polaridad."),
 ("base_peak_intensity","Aparece en el esquema de bibliotecas. No encontré ponderación directa por intensidad absoluta del espectro de consulta en las rutas auditadas.","R76 la probó como peso relativo entre mediciones de una molécula. No produjo más top 3. Depende también de adquisición y señal total."),
 ("adduct","Se usa para convertir precursor a masa neutra y en los modelos.","Concordancia de distintos iones de una molécula. El panel etiquetado solo tiene [M+H]+."),
 ("ionization_mode","Usado por modelos y filtro de polaridad de ExtLib.","Evaluar si la estructura explica simultáneamente productos positivos y negativos. Solo se midió cobertura en el test público."),
 ("instrument_type","Se usa como metadato en Engine 2.","Fijar dominio al comparar referencias. Todos los espectros de los dos archivos son timsTOF."),
 ("collision_energy_ev","El motor congelado conserva resumen y número de energías. El scorer público auditado usa la media y si se conoce la energía.","Contrastar la curva de cada producto. Conservar si la medición fue individual o escalonada."),
 ("collision_energy_orig","La cadena conserva el signo y la secuencia informada por el laboratorio.","Validar polaridad y lectura de energías. Una mezcla 20/40/60 genera un único espectro observado."),
 ("collision_energy_orig_units","Campo de metadatos presente en la ingestión.","Asegurar unidades comparables. En estos archivos siempre dice eV.")]


def h(x):
    return escape(as_text(x))


def report(cases,table,perm):
    profile=load(HERE/"column_profile.json")
    paired=load(HERE/"paired_acquisitions.json")["summary"]["mixed_vs_40"]
    contract=load(HERE/"feature_contract.json")
    formate=next(x for x in contract["rows"] if x["adduct"]=="[M+CH2O2-H]-")
    def rank(v):
        return str(v) if v else "fuera"
    def p(x):
        return "<p>"+x+"</p>"
    def row(v):
        return "<tr>"+"".join("<td>"+str(t)+"</td>" for t in v)+"</tr>"
    def grid(head,rows):
        return '<div class="scroll"><table><thead><tr>'+"".join("<th>"+h(v)+"</th>" for v in head)+"</tr></thead><tbody>"+"".join(row(v) for v in rows)+"</tbody></table></div>"
    def evidence(c):
        pairs=c["contrasts"]
        def fmt(k):
            if k not in pairs:
                return "ninguno entre los examinados"
            a=pairs[k]
            return f'{a["mz"]:.4f} ({a["intensity"]:.0%} del pico base a {a["ce"]:.0f} eV)'
        return grid(["Mejor pico explicado solo por la respuesta","Solo por el líder V589","Explicado por ambos"],
                    [[fmt("truth_only"),fmt("leader_only"),fmt("shared")]])
    styles="""body{font:17px/1.55 system-ui,sans-serif;color:#192d33;margin:auto;max-width:1050px;padding:20px;background:#fafaf7}h1,h2,h3{line-height:1.2}h1{font-size:2.25em}h2{margin-top:1.8em}h3{margin:.25em 0}a{color:#12595e}article,aside{background:white;border:1px solid #bacbc7;border-radius:9px;padding:18px;margin:20px 0}summary{cursor:pointer;font-weight:650}details{margin:.7em 0}th,td{vertical-align:top;border-bottom:1px solid #d8e2dc;padding:7px;text-align:left}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:.89em}code{overflow-wrap:anywhere}nav a{display:inline-block;margin:4px 9px 4px 0}.muted{color:#40565b}li{margin:.4em 0}@media print{body{background:white}article{break-inside:avoid}}"""
    body=["<!doctype html><html lang='es'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
          "<title>Qué moléculas recuperó la revisión química de V589</title><style>"+styles+"</style><main>",
          "<h1>Qué moléculas recuperó la revisión química de V589</h1>",
          p("40 moléculas etiquetadas · 137 espectros timsTOF · 11 de noviembre de 2026. Los rangos reproducen la métrica por conectividad normalizada. La estereoquímica exacta puede quedar indeterminada."),
          p("V589 puso 17 respuestas primeras y 22 entre las tres primeras. Entre los 23 fallos de primer lugar, la revisión química histórica puso 19 primeras y una segunda. Las 17 primeras correctas de V589 también quedaron primeras en la revisión. De las 18 que V589 dejó fuera del top 3, la revisión recuperó 15. De las 16 fuera de su top 25 recuperó 13. Los fallos compartidos fueron la 4-metilumbeliferona, la oximatrina y la benzomalvina C."),
          p("La revisión R71 eligió tres estructuras antes de abrir las respuestas. Se apoyó en los paquetes del motor anterior, hipótesis de productos conocidos y, cuando correspondía, catálogos y bibliografía públicos. Se verificaron el sello y las 120 estructuras. La comparación actual usa las listas reales de V589 sobre el mismo panel histórico enmascarado, con 24 identidades retiradas y 16 intactas en el diseño. Los pesos públicos pueden haber visto identidades de entrenamiento. Este resultado retrospectivo no estima el marcador oculto ni demuestra identificación de estructuras inéditas."),
          p("En 22 de los 23 errores, el líder de V589 tenía la misma fórmula que la respuesta. En los 13 rescates que estaban fuera del top 25, la estructura también faltaba del paquete de candidatas que recibió la revisión química. Los 13 aciertos exigieron proponer explícitamente una estructura adicional. El ejemplo de la chaetocina ilustra la diferencia: las pérdidas compatibles con dos azufres permitieron buscar un dímero con puentes disulfuro. Conocer la estructura documentada aportó la colocación de los grupos hidroximetilo."),
          "<nav><a href='#casos'>23 fallos</a> <a href='#columnas'>12 columnas</a> <a href='#medidas'>Mediciones</a> <a href='#controles'>17 controles</a></nav>",
          "<h2 id='medidas'>¿Qué se puede automatizar hoy?</h2>",
          p("A contiene los 25 candidatos de V589. B suma las estructuras generadas por R75 y las elegidas previamente en R71, incluidas las buscadas con bibliografía. La respuesta está en A para 24 de 40 moléculas y en B para 38. B sirve para medir si una regla logra elegir entre las estructuras disponibles. Su cobertura depende en parte de propuestas químicas humanas o asistidas."),
          p("La regla combina masas de fragmentos por uno o dos cortes con la energía de colisión y una ponderación por intensidad del pico base. Esta última opera entre espectros de una misma molécula. Los brazos de masa, fragmentos y energía se evalúan sobre las mismas consultas. En empates se conserva la prioridad de V589 y después un hash fijo. «Proteger» conserva la lista completa de V589 cuando la similitud de biblioteca alcanza 0,90."),
          grid(["Método","Catálogo","Top 1 / 40","Top 3 / 40","Top 25 / 40","MRR@25","Nuevos / perdidos en top 3 vs V589"],[
              [label,catalog,table[n]["top1"],table[n]["top3"],"—" if n=="R71" else table[n]["top25"],
               "—" if n=="R71" else f'{table[n]["mrr"]:.4f}', f'{table[n]["gained3"]} / {table[n]["lost3"]}']
              for n,label,catalog in [("V589","V589","A"),("R71","Elección química previa (3 opciones)","abierto")]+
              [(tag+"_"+mode,label,cat) for tag,cat in [("base","A"),("expanded","B")] for mode,label in
              [("mass","Masa"),("ms2","Fragmentos sin energía"),("energy","+ evolución con energía"),("bpi","+ intensidad del pico base"),("protected","+ proteger biblioteca")]]]),
          p("Control negativo. Sobre A, al permutar 200 veces las energías dentro de cada consulta, el número de top 3 estuvo entre %d y %d (mediana %.0f). Con las energías reales hubo %d. En B la mediana permutada fue %.0f y el resultado real fue %d. Estas comparaciones describen esta regla y este panel."%(*perm["base"]["range_random_top3"],perm["base"]["median_random_top3"],perm["base"]["actual_top3"],perm["expanded"]["median_random_top3"],perm["expanded"]["actual_top3"])),
          "<h2 id='columnas'>Qué se hizo con las 12 columnas disponibles</h2>",
          grid(["Columna","Uso observado en V589 o sus motores","Qué permite contrastar"],[[f"<code>{h(n)}</code>",h(a),h(b)] for n,a,b in fields]),
          p(f"Prueba directa con el codificador de metadatos que comparten los dos scorers neuronales de la reproducción. Al introducir el aducto de formiato tal como aparece en los datos, <code>[M+CH2O2-H]-</code>, devuelve el código {formate['code']} de aducto desconocido. Su sinónimo <code>[M+FA-H]-</code> devuelve {contract['formate_alias_code']}. Afecta a {formate['spectra']} espectros de {formate['molecules']} moléculas del archivo público. La polaridad sigue disponible y la comprobación física sí contempla la grafía larga. Se desconoce si sustituir el código ayudaría a estos pesos ya entrenados."),
          p("En los 137 espectros etiquetados, el instrumento, el aducto, la polaridad y las unidades son constantes. En el archivo público local, 97 de 400 moléculas tienen ambas polaridades y 108 tienen varios aductos. Hay 274 con una adquisición escalonada y 222 con una escalonada y una individual a 40 eV en algún aducto."),
          p(f'Al exigir el mismo aducto, polaridad, instrumento y un precursor compatible quedan {paired["pairs"]} pares de {paired["molecules"]} moléculas. En {paired["molecules_with_extra_left"]} moléculas, al menos uno de los diez productos dominantes de la adquisición escalonada no alcanzó el 1 % del pico base a 40 eV o no se observó allí. En {paired["molecules_with_extra_right"]} se dio el fenómeno inverso. Coseno mediano por molécula {paired["median_cosine"]:.3f}. No hubo un par repetido a 40 eV en iguales condiciones para cuantificar variación instrumental. Son señales adicionales observadas, con identidad desconocida en este archivo.'),
          p("En entrenamiento también hay identidad, fórmula verdadera y procedencia. Incluirlas como entrada de una consulta desconocida revelaría la respuesta o introduciría atajos. La fórmula calculada para cada estructura candidata sí se puede usar. Retención cromatográfica, movilidad calibrada y MS³ no están entre las doce columnas."),
          p("Rutas verificadas en el proyecto: <code>source0480/frozen/cell_39.py</code> prepara los espectros, <code>eng/casmi_engine.py</code> arma las entradas del motor, <code>public_bundle/features.py</code> construye las variables de Sanpier y la celda ExtLib de V589 compara precursores y fragmentos. El alcance es el código accesible y las entradas verificables de los pesos."),
          "<h2 id='casos'>Los 23 primeros lugares fallidos de V589</h2>",
          p("Cada ficha conserva la elección registrada antes de conocer la respuesta. Las observaciones contra el líder específico de V589 se calcularon después de abrirla. En la prueba de cortes un pico puede coincidir por casualidad y los reordenamientos químicos pueden producir picos no predichos. Un fragmento compartido no resuelve una posición por sí solo."),
          "<nav>"+" ".join(f"<a href='#{i}'>{i}</a>" for i,c in cases.items() if c["rank"]["V589"]!=1)+"</nav>"]
    for i,c in cases.items():
        r=c["rank"]
        if r["V589"]==1: continue
        v=c["vitals"]["change"]
        body.extend([f"<article id='{i}'><h3>{i} · {h(c['name'])}</h3>",
            p(f"<b>Respuesta en V589</b> {rank(r['V589'])} de 25 · <b>Elección química sellada</b> {rank(r['R71'])} de 3 · <b>Regla de energía e intensidad</b> {rank(r['base_bpi'])} de 25 en A y {rank(r['expanded_bpi'])} de 25 en B."),
            p("Fórmula de la respuesta <b>"+h(c["formula"])+"</b>. Fórmula del primer candidato de V589 <b>"+h(c["leader_formula"])+"</b>. "+("La respuesta figura en el catálogo B." if c["in_expanded"] else "La respuesta falta incluso en el catálogo B.")),
            p("<b>Razonamiento escrito antes de abrir la respuesta.</b> "+h(c["earlier_chemistry"])),
            p("<b>Qué se observó.</b> "+h(c["earlier_observations"])),
            p("<b>Al comprobar la respuesta.</b> "+h(re.sub(r"https?://\S+","",c["interpretation"]))+" <small>Los puestos y códigos C de esta explicación pertenecen al paquete histórico. El puesto de V589 figura arriba.</small>"),
            p("<b>Qué queda ambiguo y qué dato ayudaría.</b> "+h(re.sub(r"https?://\S+","",c["limitation"]))),
            p(f"<b>Medición por energía.</b> El producto que más cambió fue m/z {v['mz']:.4f}. Pasó de {v['low']:.0%} a {v['ev_low']:.0f} eV a {v['high']:.0%} a {v['ev_high']:.0f} eV, relativo al pico base de cada medición. Un cero indica que no quedó entre los productos seleccionados."),
            "<details><summary>Comparar la estructura verdadera con el líder exacto de V589</summary>",
            p("Líder V589 <code>"+h(c["leader_smiles"])+"</code>. Respuesta <code>"+h(c["true_smiles"])+"</code>. "+
              ("El líder coincide con el motor anterior del paquete R71." if c["leader_matches_earlier"] else "El líder cambió respecto del paquete R71 que vio la revisión química.")),
            evidence(c),p("Coincidencias calculadas tras conocer las respuestas, hasta 60 productos por espectro, hasta dos cortes y transferencias de H. Las columnas «solo» se refieren exclusivamente a estas dos estructuras y a ese simulador."),"</details>",
            "<details><summary>Las tres estructuras elegidas y las mediciones originales</summary>",
            grid(["Puesto sellado","Estructura elegida antes de saber la respuesta","Fórmula"],[[x["rank"],"<code>"+h(x["smiles"])+"</code>",h(x["formula"])] for x in c["choices"]]),
            grid(["Energía (eV)","Precursor m/z","Intensidad del pico base","Picos registrados"],[[a["energy"],f'{a["precursor"]:.5f}',f'{a["bpi"]:g}',a["products"]] for a in c["spectra"]]),"</details>"])
        urls=[s for s in c["sources"] if isinstance(s,dict) and str(s.get("url","")).startswith(("https://","http://"))]
        if urls:
            body.append("<details><summary>Fuentes usadas en la elección previa</summary><ul>"+"".join("<li><a href='"+escape(s["url"],quote=True)+"'>"+h(s.get("used_for") or s["url"])+"</a></li>" for s in urls)+"</ul></details>")
        body.append("</article>")
    body+=["<h2 id='controles'>Las 17 moléculas que V589 ya acertaba</h2>",
           grid(["Caso","Identidad verificada o clave","V589","Elección química","Regla energía e intensidad en A"],[[i,h(c["name"]),1,rank(c["rank"]["R71"]),rank(c["rank"]["base_bpi"])] for i,c in cases.items() if c["rank"]["V589"]==1]),
           "<h2>Siguiente prueba con posibilidad de recuperar estructuras</h2>",
           p("Congelar un catálogo general antes de elegir las nuevas consultas. Recuperar por masa, aducto y familias de fragmentos las estructuras ausentes de los 25 de V589. Mantener variantes que conservan masa y cambian conectividad, por ejemplo N-óxido frente a C–OH. En consultas con varios modos, exigir que distintas mediciones respalden una candidata frente a sus isómeros. Comparar V589 y V589 más este módulo en las mismas consultas, contando respuestas nuevas dentro del top 25 y del top 3, aciertos desplazados y MRR. Usar isómeros competidores y referencias emparentadas, con las identidades de las consultas excluidas de la biblioteca antes de predecir."),
           "</main></html>"]
    out="\n".join(body)
    assert out.count("<article id=")==23 and set(profile["r74"]["fields"])=={f[0] for f in fields}
    (HERE/"INFORME.html").write_text(out,encoding="utf8")


if __name__=="__main__":
    cases,table,perm=evaluate()
    report(cases,table,perm)
    print(json.dumps(dict(metrics=table, shuffled=perm)))
