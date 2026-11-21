"""Write the experiment record and complete every paired comparison when the cloud baseline arrives."""
import argparse
from datetime import datetime,timezone
import time

import numpy as np
import pandas as pd

from common import EXP,HERE,RESULTS,WORK,read,save,sha


def fmt(v,sign=False):
    return (f"{v:+.5f}" if sign else f"{v:.5f}").replace(".",",")


def report():
    panel=read(RESULTS/"panel.json")
    model=read(RESULTS/"model.json")
    sig=read(RESULTS/"signals.json")["arms"]
    replica=read(RESULTS/"replica.json")["conditions"]
    rpanel=read(RESULTS/"replica_panel.json")
    text=["R94 · Decidir si una referencia espectral debe cambiar el primer puesto de V589","",
          f"El protocolo reservó {panel['reserve']} moléculas de otros tantos esqueletos y utilizó {panel['development']} esqueletos para desarrollar la regla. "
          "La reserva contiene 112 moléculas de RIKEN y 24 de Enveda-180. La molécula de una consulta se excluye de las bibliotecas internas de V589. "
          "La etapa externa abierta admite una medición independiente de la misma identidad. También se estudia su retirada controlada.","",
          "Resultados de identificación espectral antes de consultar al clasificador de V589","",
          "Banco y condición                             Consultas   Con referencia   Hits   Correctos   Falsos   Vetos correctos*   Vetos erróneos*"]
    for stage,label in [("independent","MassBank independiente"),("dual","Las dos bibliotecas públicas")]:
        for mode,m in [("open","abierta"),("withdrawn","retirada")]:
            d=sig[stage][mode]["all"]
            text.append(f"{label+', '+m:<46}{d['n']:>5}{d['has_exact_reference']:>17}{d['native_hits']:>7}{d['correct']:>12}"
                        f"{d['native_hits']-d['correct']:>9}{d['blocked_false']:>18}{d['blocked_true']:>17}")
    text+=["","* Un veto correcto bloquea una coincidencia falsa. Un veto erróneo bloquea una coincidencia genuina. "
           "Hit indica que se superó el criterio espectral. La protección del líder que ya aplica V589 se incorpora al comparar puestos.",
           "",
           f"En el banco independiente, {sig['independent']['open']['all']['has_exact_reference']} de las 136 consultas tenían una referencia de su identidad en la ventana real y la polaridad admitida. "
           "En 80 se había reconocido la estructura al construir los estratos, antes de imponer la ventana del precursor medido. "
           "Las consultas usan TOF. Las referencias primarias proceden de registros MassBank MS2 en analizadores Fourier, con un depositante identificado. "
           "Se excluyeron RIKEN, CASMI y las copias de las consultas por masa e intensidad normalizada. "
           "Las 24 consultas timsTOF de Enveda no generaron una coincidencia nativa en el banco principal.",
           f"En el análisis con las dos bibliotecas originales, {read(RESULTS/'dual_native_search.json')['winning_references_duplicating_own_query']} de los {sig['dual']['open']['all']['native_hits']} ganadores reproducían las masas y las intensidades normalizadas de su propia consulta a la precisión de la huella. "
           "Estas mediciones se conservan para reproducir la implementación pública. La prueba entre adquisiciones independientes se informa por separado.",
           "",
           f"Se ajustó una regresión logística con 13 variables. El umbral de aceptación fue {model['threshold']:.2f}. "
           f"En calibración conservó {model['calibration']['true_accepted']} coincidencias correctas de {model['calibration']['positives']} y bloqueó "
           f"{model['calibration']['false_blocked']} de {model['calibration']['negatives']} falsas. Se selló antes de puntuar la reserva.",
           "",
           "Réplica de la decisión en nuevos laboratorios","",
           f"Después de observar tres coincidencias falsas en la condición abierta principal se registró una réplica con el mismo modelo y umbral, sin reajuste. "
           f"Incluyó {rpanel['identities']} esqueletos distintos procedentes de {len(rpanel['query_institutions'])} instituciones depositantes, con {rpanel['spectra']} adquisiciones LC-ESI-QTOF.",
           f"Con las referencias abiertas hubo {replica['open']['hits']} coincidencias. El modelo conservó {replica['open']['model']['accepted_true']} correctas y dejó pasar "
           f"{replica['open']['model']['accepted_false']} incorrectas. El control fijo de coseno 0,90 bloqueó {replica['open']['strict']['blocked_false']} incorrectas y "
           f"{replica['open']['strict']['blocked_true']} correctas. La réplica evalúa únicamente la decisión de biblioteca.",
           "",
           "Comparación emparejada de los puestos de V589",""]
    final=RESULTS/"metrics.json"
    if final.is_file():
        result=read(final)["arms"]
        core=read(RESULTS/"core_receipt.json")
        text.append(f"El notebook privado, versión {core['version']}, devolvió las {core['n']} listas anteriores a la última biblioteca. "
                    "Se mantuvo la protección nativa de 0,90 por confianza interna. Se usó la primera aparición de la identidad oficial hasta el puesto 25.")
        text+=["","Banco y condición                           Política        Top 1   Top 25      MRR      Δ MRR     Gana 1   Pierde 1"]
        for stage,label in [("independent","MassBank independiente"),("dual","Dos bibliotecas")]:
            for mode,m in [("open","abierta"),("withdrawn","retirada")]:
                for arm,name in [("base","Previa"),("native","V589"),("strict","Coseno 0,90"),("model","R94")]:
                    d=result[stage][mode]["all"][arm]
                    text.append(f"{label+', '+m:<43}{name:<13}{d['top1']:>6}{d['top25']:>9}{fmt(d['mrr']):>10}{fmt(d['delta'],True):>11}{d['gained_top1']:>10}{d['lost_top1']:>11}")
        p=result["independent"]["open"]["all"]["model"]
        text+=["",f"En el contraste primario el cambio de R94 fue {fmt(p['delta'],True)} de MRR@25. El intervalo del 95 % por esqueleto fue "
               f"[{fmt(p['ci95'][0],True)}, {fmt(p['ci95'][1],True)}]. "
               f"En las dos bibliotecas abiertas, el cambio medido fue {fmt(result['dual']['open']['all']['model']['delta'],True)}.",
               "El modelo aprendido incumplió el criterio de avance. Se descarta su incorporación en una submission. "
               "La selección por disponibilidad de referencia enriquece el panel y la mezcla del test oculto es desconocida."]
        rows=pd.read_csv(RESULTS/"puestos_por_consulta.csv")
        for stage,label in [("independent","MassBank independiente"),("dual","Dos bibliotecas")]:
            a=result[stage]["open"]
            v=rows[rows.stage.eq(stage)&rows["mode"].eq("open")]
            discovered=int((v.base.eq(0)&v.native.gt(0)).sum())
            recovered=int((v.base.gt(1)&v.native.eq(1)).sum())
            displaced=int((v.base.eq(1)&v.native.ne(1)).sum())
            expelled=int((v.base.gt(0)&v.native.eq(0)).sum())
            text.append(f"{label}. Frente a la lista anterior, V589 incorporó {discovered} respuestas que faltaban por completo, "
                        f"elevó al primer puesto {recovered} que ya figuraban entre las posiciones 2 y 25, desplazó a {displaced} líderes correctos "
                        f"y expulsó {expelled} respuestas del top 25. Hubo {a['promotions']} cambios efectivos de lista por la regla nativa. "
                        f"Un selector perfecto entre promover y conservar habría recuperado como máximo {fmt(a['oracle_veto_gain'],True)} de MRR "
                        f"sobre las {core['n']} moléculas, con {a['harmful_native_promotions']} promociones perjudiciales observadas.")
    else:
        text.append("Kaggle está calculando los puestos anteriores a la biblioteca. Ya se sellaron las decisiones de los dos métodos. "
                    "En la condición abierta con ambas bibliotecas son idénticas para las 136 consultas. En el banco independiente el único veto afecta a una identidad genuina, "
                    "por lo que el modelo aprendido tampoco puede aumentar el MRR en ese panel. Los puestos y el coste exacto del control de 0,90 se añadirán al recibir el resultado.")
    errors=RESULTS/"isomer_errors.json"
    if errors.is_file():
        audit=read(errors)
        cases=audit["open_independent_cases"]
        iso=next((row for row in cases if "Isocaffeine" in row["true_names"] and "Caffeine" in row["candidate_names"]),None)
        text+=["","Errores en las dos muestras con referencias independientes", "",
               f"Hubo {len(cases)} confusiones con la biblioteca abierta. En {audit['missing_reference']} faltaba una referencia admisible de la respuesta. "
               f"En la réplica, los {sum(r['panel']=='replica' for r in cases)} errores procedían de {', '.join(sorted({r['source'] for r in cases if r['panel']=='replica'}))}."]
        if iso:
            text.append(f"Para la isocafeína, la biblioteca propuso cafeína. El modelo asignó una probabilidad de acierto de {iso['probability']:.3f} y el coseno superó 0,90. "
                        "Los nombres y las dos identidades se verificaron en los registros de MassBank.")
    visible=RESULTS/"visible_coverage.json"
    if visible.is_file():
        sample=read(visible)
        d=sample['banks']['dual']
        text+=["","Cobertura sobre los ejemplos oficiales visibles", "",
               f"Se examinaron las {sample['queries']} consultas, con {sample['spectra']} espectros timsTOF y los aductos originales del archivo de ejemplo de Kaggle. "
               f"Las dos bibliotecas tenían al menos un registro en la ventana de precursor y polaridad de {d['with_reference_in_precursor_and_polarity']} consultas. "
               f"En {d['hits']} consultas se superó la regla de cuatro picos y coseno de 0,80. Kaggle sustituye este archivo por el test oculto durante la ejecución competitiva."]
    scope=RESULTS/"catalogue_scope.json"
    if scope.is_file():
        catalog=read(scope)
        text+=["","Cobertura de recuperación estructural", "",
               f"La selección original desactivó la recuperación mediante el catálogo de entrenamiento para {catalog['masked_from_train']} identidades cuya presencia no acreditaban COCONUT o la selección de MassBank. "
               f"Una comprobación posterior en PubChem confirmó {catalog['confirmed_cid_keys']} de ellas. PubChem permaneció disponible en el motor público. "
               "Ninguna de las 25 consultas recibió un candidato de las bibliotecas externas. "
               f"Entre las {catalog['active_queries']} consultas con coincidencia, {len(catalog['active_queries_near_any_masked_structure'])} tenía una estructura excluida del primer catálogo en su ventana de masa."]
    addendum=RESULTS/"challenger_metrics.json"
    if addendum.is_file():
        paired=read(addendum)["arms"]
        hist=read(RESULTS/"challenger_model.json")
        text+=["","Comparación adicional con la molécula que ya lideraba la lista","",
               "Se definió después de conocer qué coincidencias espectrales eran correctas en la reserva y antes de recibir los puestos nuevos de V589. "
               "Se ajustó solo en las 500 consultas históricas de R80. La respuesta de entrenamiento fue el cambio de MRR al promover la estructura. "
               "Intervinieron el puesto de la candidata, los dos motores, PubChem, ICE, GL, Sanpier, V80 y la probabilidad espectral.",
               f"El ajuste usó {hist['n']} intervenciones históricas de {hist['identities']} consultas. En {hist['independent_gain_queries']} consultas hubo alguna ganancia "
               f"y en {hist['independent_loss_queries']} alguna pérdida. La regla y sus coeficientes se congelaron antes de descargar los puestos de las 136 moléculas."]
        for stage,name in [("independent","MassBank independiente"),("dual","Las dos bibliotecas")]:
            for mode,condition in [("open","abierta"),("withdrawn","retirada")]:
                x=paired[stage][mode]
                a=x["all"]
                text.append(f"{name}, condición {condition}. MRR@25 {fmt(a['mrr'])}, diferencia {fmt(a['delta'],True)} "
                    f"con IC95 [{fmt(a['ci95'][0],True)}, {fmt(a['ci95'][1],True)}]. "
                    f"Primeros puestos ganados {a['gained_top1']}, perdidos {a['lost_top1']}. Vetos efectivos {x['vetoes']}, incluidos {x['vetoes_true']} genuinos.")
        text.append("Estos resultados son exploratorios. El archivo results/comparacion_lider_por_consulta.csv permite comprobar las decisiones y sus consecuencias.")
    elif (RESULTS/"challenger_model.json").is_file():
        text+=["","La comparación adicional frente al líder usa los motores y los puntajes neuronales de V589. Sus coeficientes quedaron fijados en R80. "
               "COMPARACION_LIDER.txt documenta que la exactitud espectral de la nueva reserva ya se conocía. Los puestos nuevos se puntúan al recibir la corrida."]
    retrospective=RESULTS/"historical_crossfit.json"
    if retrospective.is_file():
        back=read(retrospective)["arms"]
        text+=["","Comprobación retrospectiva en R80", "",
               "Se reentrenó el mismo comparador excluyendo en cada predicción el esqueleto correspondiente, con todas sus consultas y condiciones. "
               "La comparación mantuvo las 500 moléculas de 436 esqueletos en el denominador y el umbral fijo. R80 ya había motivado esta hipótesis."]
        for bank,label in [("independent","MassBank independiente"),("dual","Las dos bibliotecas")]:
            opened=back[bank]["open"]
            h=opened["all"]
            control=opened["fixed_cosine_090"]
            text.append(f"{label}, referencias abiertas. Se recuperaron {h['gained_top1']} primeros puestos y se perdieron {h['lost_top1']}. "
                        f"Cambio de MRR@25 {fmt(h['delta'],True)}, IC95 por esqueleto [{fmt(h['ci95'][0],True)}, {fmt(h['ci95'][1],True)}]. "
                        f"Con el coseno fijo de 0,90 se ganaron {control['gained_top1']} y se perdieron {control['lost_top1']} primeros puestos. "
                        f"Su cambio de MRR@25 fue {fmt(control['delta'],True)}.")
        text.append("Todos los cambios en el primer puesto de la regla aprendida con ambas bibliotecas abiertas ocurrieron en enveda-np-examples. "
                    "En las 250 moléculas de enveda-180 se conservaron todos los puestos de las respuestas.")
    text+=["","Archivos de comprobación","",
           "PROTOCOL.txt y REPLICA.txt fijan el diseño y los criterios. results/panel.json y results/replica_panel.json documentan las muestras. "
           "results/model.json conserva las 13 variables, la calibración y los coeficientes. results/coincidencias_por_consulta.csv y "
           "results/replica_por_consulta.csv conservan cada candidato, su identidad y las decisiones. La celda pública original reprodujo las mismas nominaciones.",
           "Los puestos del V589 completo se guardan en results/puestos_por_consulta.csv tras la ejecución privada y sus intervalos en results/metrics.json. "
           "Este experimento no consumió un envío a la competencia."]
    (HERE/"RESULTS.txt").write_text("\n".join(text)+"\n",encoding="utf-8",newline="\n")


def finalize():
    from check_contracts import validate
    from evaluate import rankings
    for stage in ("independent","dual"):
        validate(stage,core=True)
    rankings()
    g=read(RESULTS/"metrics.json")
    frame=pd.read_csv(RESULTS/"puestos_por_consulta.csv")
    assert sha(RESULTS/"puestos_por_consulta.csv")==g["per_query"] and len(frame)==4*g["paired_reserve"]
    for (stage,mode),group in frame.groupby(["stage","mode"]):
        assert group.scaffold.is_unique
        for arm in ("base","native","model","strict"):
            ranks=group[arm].to_numpy(int)
            value=sum(1/int(rank) for rank in ranks if rank)/len(ranks)
            assert abs(value-g["arms"][stage][mode]["all"][arm]["mrr"])<1e-12
    dual=frame[frame.stage.eq("dual")&frame["mode"].eq("open")]
    clean=frame[frame.stage.eq("independent")&frame["mode"].eq("open")]
    assert dual.model.equals(dual.native)
    assert not any((v>0 and (b==0 or v<b)) for v,b in zip(clean.model,clean.native))
    record=read(RESULTS/"signals.json")
    assert record["rows"]==sha(RESULTS/"coincidencias_por_consulta.csv")
    replica=read(RESULTS/"replica.json")
    assert replica["rows"]==sha(RESULTS/"replica_por_consulta.csv")
    save(RESULTS/"verified.json",dict(query_rows=len(frame),scaffolds=len(dual),raw_native_open_checks=2*len(dual),
           replica_queries=replica["conditions"]["open"]["n"],metrics=sha(RESULTS/"metrics.json"),code=sha(HERE/"close.py")))
    report()
    p=g["arms"]["independent"]["open"]["all"]["model"]
    token="R94 PROMOCIONES EXTERNAS EVALUADAS."
    status=EXP/"STATUS.txt"
    if token not in status.read_text(encoding="utf-8"):
        stamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with status.open("a",encoding="utf-8",newline="\n") as out:
            out.write(f"\n{stamp} {token} Reserva de {len(dual)} esqueletos con V589 completo. En MassBank independiente, diferencia "
                f"{fmt(p['delta'],True)} MRR@25 frente a V589, {p['gained_top1']} primeros ganados y {p['lost_top1']} perdidos. "
                f"Con ambas bibliotecas, las decisiones de R94 y V589 coincidieron en todas las consultas abiertas. Réplica espectral en "
                f"{replica['conditions']['open']['n']} moléculas nuevas. Sin envío. Ver experiments/r94_external_promotions/RESULTS.txt.\n")


def document():
    from check_contracts import verify_complete_lists
    verify_complete_lists()
    report()
    main=read(RESULTS/"metrics.json")["arms"]
    paired=read(RESULTS/"challenger_metrics.json")["arms"]
    a=main["independent"]["open"]["all"]["model"]
    c=main["dual"]["open"]["all"]["strict"]
    b=paired["dual"]["open"]["all"]
    desc=(f"En 136 estructuras nuevas, el modelo que evaluó solo la coincidencia espectral dio {fmt(a['delta'],True)} de MRR@25 frente a V589 "
          "con referencias independientes. Con las dos bibliotecas originales aceptó las mismas coincidencias que V589. "
          f"En esas dos bibliotecas el comparador que también utilizó las puntuaciones de la candidata y del líder recuperó {b['gained_top1']} primeros "
          f"puestos y perdió {b['lost_top1']}, con un cambio de {fmt(b['delta'],True)} e intervalo del 95 % [{fmt(b['ci95'][0],True)}, {fmt(b['ci95'][1],True)}]. "
          f"Elevar el coseno a 0,90 produjo {fmt(c['delta'],True)}, con {c['gained_top1']} primeros ganados y {c['lost_top1']} perdidos. "
          "La réplica de identificación espectral en 440 estructuras de 13 instituciones confirmó que el primer modelo aceptaba isómeros. No se consumió un envío.")
    handoff=EXP.parent/"docs/TRASPASO_20261111.md"
    heading="## Evaluación de las promociones espectrales de V589"
    if heading not in handoff.read_text(encoding="utf-8"):
        with handoff.open("a",encoding="utf-8",newline="\n") as out:
            out.write("\n"+heading+"\n\n"+desc+" [Informe R94](../experiments/r94_external_promotions/RESULTS.txt) · "
                      "[Puestos por molécula](../experiments/r94_external_promotions/results/comparacion_lider_por_consulta.csv)\n")
    token="R94 COMPARACIÓN CON EL LÍDER VERIFICADA."
    status=EXP/"STATUS.txt"
    if token not in status.read_text(encoding="utf-8"):
        stamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with status.open("a",encoding="utf-8",newline="\n") as out:
            out.write(f"\n{stamp} {token} {desc}\n")
    print(desc,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["report","finish","follow","document"])
    opt=p.parse_args().action
    if opt=="report":
        report()
    elif opt=="document":
        while not (RESULTS/"challenger_metrics.json").is_file():
            state=read(RESULTS/"core_state.json")
            if state["phase"] in {"ERROR","CANCELED","CANCELLED"} and not (RESULTS/"core_receipt.json").exists() and (WORK/f"remote_v{state['version']}/output_names.json").is_file():
                raise RuntimeError("Recuperar la salida del núcleo antes de completar el traspaso.")
            time.sleep(50)
        document()
    else:
        if opt=="follow":
            while not (RESULTS/"core_receipt.json").is_file():
                state=read(RESULTS/"core_state.json")
                if state["phase"] in {"ERROR","CANCELED","CANCELLED"} and (WORK/f"remote_v{state['version']}/output_names.json").exists():
                    raise RuntimeError("El núcleo requiere recuperación. Consultar el registro de Kaggle.")
                time.sleep(50)
        finalize()
