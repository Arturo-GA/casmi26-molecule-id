"""Write the experiment record and render any subsequently available V589 measurements."""
import os
from datetime import datetime,timezone

import pandas as pd

from common import CACHE,HERE,OLD_CACHE,PREV,R80,R80_CACHE,read,save,sha
from compare import identity,rank
from policy import apply_action
from stress_eval import direct_stats

NAMES={"r84":"R84, recorte final","tail":"Retirar la más débil por 40/60","two_scores":"Decisión con dos energías",
       "full":"R85 con todas las mediciones","fixed_slot":"R85, sustitución en el mismo puesto"}


def number(x,n=4):
    return f"{x:.{n}f}".replace(".",",")


def rows(title,g,conservative):
    out=[title,f"{g['n']} consultas. MRR@25 de la lista original {number(g['baseline_mrr'])}.",
         "Método                                     Altas   Expulsadas   Bajan dentro   MRR@25"]
    for key in NAMES:
        z=conservative if key=="fixed_slot" else g[key]
        out.append(f"{NAMES[key]:<42} {z['entered']:>4} {z['expelled']:>11} {z['lower_inside']:>14} {number(z['mrr25']):>8}")
    return out+[""]


def real_conservative():
    path=R80_CACHE/"remote_v1/r80_blind_rankings.csv"
    genuine=read(HERE/"v589_results.json")
    sealed=CACHE/"v589_actions.json"
    assert sha(path)==genuine["baseline"] and sha(sealed)==genuine["blind_actions"]
    a=read(sealed)["by_query"];nominations=read(OLD_CACHE/"r84_actions.json")
    original=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("molecule_id").smiles.to_dict()
    truth=pd.read_csv(R80_CACHE/"evaluation_only.csv").set_index("query").key
    frame=pd.read_csv(HERE/"v589_by_query.csv")
    attained=[]
    for q,old in zip(frame["query"],frame.baseline):
        if "full" not in a[q]:
            attained.append(int(old));continue
        j=a[q]["full"][1];new=identity(nominations["actions"][q]["genuine"])
        before=[identity(s.strip()) for s in original[q].split(";") if s.strip()]
        attained.append(rank(apply_action(before,new,(j,j)),truth[q]))
    frame["fixed_slot"]=attained
    result=dict(all=direct_stats(frame),reserve=direct_stats(frame[frame.reserve]),
                reserve_by_source={s:direct_stats(g) for s,g in frame[frame.reserve].groupby("source")})
    save(HERE/"v589_fixed.json",result)
    return result


def append_status(marker,entry):
    path=HERE.parent/"STATUS.txt"
    if marker not in path.read_text(encoding="utf-8"):
        when=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with path.open("a",encoding="utf-8",newline="\n") as f:
            f.write(f"\n{when} {marker} {entry} Ver experiments/r85_selective_replacement/RESULTS.txt.\n")


def write_report():
    z=read(HERE/"results.json");stress=read(HERE/"stress_results.json");direct=read(HERE/"fixed_slot_diagnostic.json")
    hold=z["external_test"]["all"];dev=z["catalog_development"]["all"];s=stress["all"]
    receipt=read(HERE/"net_receipt.json");fit=read(HERE/"model_lock.json")["fit"]
    diagnostics=read(HERE/"column_evidence.json");ap=diagnostics["average_precision"]
    nat=z["catalog_development"]["by_source"]["enveda-np-examples"]
    lines=["CASMI 2026 · R85 · Conservar estructuras correctas al incorporar una candidata nueva","",
        "Dos expulsiones del experimento anterior",
        "En las 301 consultas de desarrollo, R83 promovía directamente a primer puesto y desplazó 20 líderes correctos en naturales. R84 preservó el líder, pero al insertar en segundo recortó dos estructuras correctas en el puesto 25. Otras siete bajaron un puesto dentro de la lista.",
        "CFSGHOUNWFZSJQ. La molécula correcta ocupaba el lugar espectral 11 entre 169. Las mediciones escalonada y negativa dieron mayor respaldo a la correcta que a la nueva candidata. R85 retiró la estructura del puesto 11 de la lista de popularidad y la correcta siguió en el 25.",
        "QWRCKNHABXQISK. La molécula correcta era la segunda de 50 por puntuación espectral y superaba por poco a la nueva a 40 eV. En los espectros a 20 eV y escalonado también obtuvo puntuaciones mayores que la nueva. R85 la conservó en el puesto 25.",
        "En ambas consultas la candidata nueva era incorrecta. Los espectros adicionales respaldaban a la estructura correcta. El control que solo usa 40 y 60 eV también evitó estas dos expulsiones al revisar explícitamente a quién retirar.",
        "El archivo auditoria_por_molecula.csv contiene las 130 consultas modificadas por R83 o R84, claves de conectividad, nombres de catálogo cuando están disponibles, candidatas sustituidas y puestos en cada brazo.","",
        "Cómo se decide",
        f"Una red condicional entrenada en Kaggle con {receipt['fit']} espectros aprovechables predice fragmentos y pérdidas para 25 combinaciones de aducto y energía. En {receipt['validation']} espectros de validación interna se contrastó por condición el espectro correcto y el de otra estructura.",
        f"Se entrenaron árboles sobre {fit['rows']} candidatas de {fit['fit_queries']} consultas que aportaron pares utilizables al ajuste. Usan {fit['features']} variables. La calibración se hizo en otros 695 compuestos y el examen posterior en 804 independientes por esqueleto. Los pesos de las redes se entrenaron fuera de esos esqueletos y de los 500 del panel R80.",
        "El modelo contrasta la nueva estructura con las ya presentes, decide si se abstiene, propone un puesto de entrada y elige cuál puede salir. Respeta el líder. En una lista completa de identidades distintas solo puede expulsar desde el puesto 11. Las vacantes y los duplicados se tratan explícitamente.",
        "La política de sustitución directa conserva las mismas admisiones y expulsiones y coloca la nueva molécula en el puesto que queda libre. Todas las demás conservan exactamente su puesto. Los aciertos recuperados más abajo aportan menos al MRR.",
        "La estimación de confianza mediante la separación entre candidatas y la calidad de las señales tiene un antecedente en el método COSMIC de Hoffmann y colaboradores. https://www.nature.com/articles/s41587-021-01045-9",""]
    lines+=rows("Reproducción en desarrollo · catálogo por masa y popularidad",dev,direct["catalog_development"])
    lines+=rows("Prueba separada por esqueleto · Enveda-180",hold,direct["external_test"])
    lines+=rows("Prueba de estrés · un compuesto por esqueleto",s,s["fixed_slot"])
    lines+=[f"Se eligieron 500 consultas por cada estrato de partida, puestos 1–10, 11–25 y 26–256. La diferencia entre el rango de selección y el rango al reconstruir los espectros afectó a {stress['selection_rank_changed']} consulta. El MRR de esta muestra es condicional a ese diseño.",
         f"De las {s['full']['changes']} decisiones R85 en estrés, {s['full']['at_risk']} afectaban listas que ya incluían la estructura correcta. Hubo {s['full']['expelled']} expulsiones. El límite binomial superior unilateral del 95 % es {number(100*s['full']['upper95_eviction_among_atrisk'],2)} % dentro de esas listas.",
         f"Frente a emplear solo las dos puntuaciones originales y sus comparaciones, el MRR de R85 completo cambió {number(hold['full_minus_two_scores'],5)} en las 804 consultas y {number(s['full_minus_two_scores'],5)} en estrés. La elección explícita de la estructura a retirar explica gran parte de la protección en estos datos.",
         f"En los {nat['n']} productos naturales del desarrollo, R85 completo conservó todos los primeros puestos y las estructuras del top 25, pero {nat['full']['lower_inside']} respuestas bajaron. Este grupo ya había sido examinado. Las dos pruebas nuevas son de Enveda-180.","",
         "Columnas y aportación de la evidencia",
         "molecule_id agrupa espectros y spectrum_id desempata réplicas de la misma adquisición. instrument_type comprueba timsTOF. adduct, ionization_mode y precursor_mz proporcionan masas neutras, errores y consistencia entre medidas. ms2_mzs y ms2_normalized_intensities aportan productos, pérdidas, entropía y dominancia. base_peak_intensity y su variación se usan como calidad de la medición. collision_energy_ev, collision_energy_orig y collision_energy_orig_units validan la energía y separan medidas individuales de escalonadas. El origen de la biblioteca y la fórmula de la respuesta quedan fuera de la decisión.",
         f"En {diagnostics['candidates']} candidatas de las {diagnostics['test_queries']} consultas de prueba que ofrecían características evaluables, la precisión media (AP) fue {number(ap['two_scores'])} con dos energías y {number(ap['full'])} con todas las mediciones. El objetivo era reconocer la estructura correcta entre incumbentes y candidata nueva. AP y MRR@25 miden tareas diferentes.",
         "Se permutaron los grupos de señales después de congelar el modelo. Las caídas de AP se detallan en column_evidence.json. Son perturbaciones de variables correlacionadas. No identifican por sí solas efectos causales de una columna.",""]
    if (HERE/"v589_results.json").exists():
        comp=read(HERE/"v589_results.json");fixed=real_conservative()
        lines+=rows("V589 real · reserva de 199 moléculas",comp["reserve"],fixed["reserve"])
        lines.append("Criterio de avance sobre V589 "+("cumplido." if comp["meets_criteria"] else "no alcanzado."))
        v=comp["reserve"]["full"]
        append_status("R85 V589 EVALUADO.",f"Reserva de 199. R85 completo incorporó {v['entered']} y expulsó {v['expelled']}. Cambio MRR@25 {v['delta']:+.5f}.")
    else:
        lines+=["V589 real · comparación pendiente",
            f"R80 figura como {read(R80/'state.json')['phase']}. Las decisiones sobre las 199 reservadas se evaluarán contra las listas selladas de V589 y las nominaciones reales de R84. El seguimiento local ejecuta v589.py y actualiza este informe al recibir ambos archivos. Hasta entonces, los valores anteriores corresponden al catálogo offline."]
    lines+=["","Uso con listas guardadas de V589",
        "predict.py acepta un Parquet con las 12 columnas del test y un CSV de V589 con molecule_id y smiles. El modo adaptive elige el puesto de inserción. El modo same-slot sustituye en el puesto de la estructura retirada. Se escribe un CSV nuevo. Los pesos y catálogos locales del proyecto son necesarios.",
        "En inferencia se puntúan los pares utilizables sin precisar la fuente de la consulta. El emparejamiento con un donante se usó para formar los controles del ensayo.",
        ".venv/Scripts/python.exe -B experiments/r85_selective_replacement/predict.py --spectra data/test.parquet --baseline RANKING_V589.csv --output ranking_r85.csv --mode adaptive",
        "","R85 se entrenó en un notebook privado de Kaggle en CPU tras alcanzarse el límite de sesiones T4. Ningún brazo realizó un envío al leaderboard."]
    dest=HERE/"RESULTS.txt";tmp=dest.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    os.replace(tmp,dest)
    append_status("R85 DECISIÓN Y ESTRÉS COMPLETOS.",
                  f"Catálogo de desarrollo N=301, R85 retuvo 22 altas y evitó 2 expulsiones de R84. En 804 consultas Enveda-180 hubo {hold['full']['entered']} altas y {hold['full']['expelled']} expulsiones. En la prueba prospectiva de 1.500 esqueletos nuevos hubo {s['full']['entered']} altas y {s['full']['expelled']} expulsiones frente a {s['r84']['expelled']} en R84. R85 completo bajó {s['full']['lower_inside']} aciertos dentro del top 25. La sustitución en el mismo puesto conservó sus rangos. Sin envío.")


if __name__=="__main__":
    write_report()
