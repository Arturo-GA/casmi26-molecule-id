"""Maintain one local results file and finish the protected insertion after R80 lands."""
import json
import os
import sys
import time
from datetime import datetime, timezone

from threadpoolctl import threadpool_limits

from curate import HERE, R80, R80_CACHE


def read(path):
    return json.loads(path.read_bytes())


def results():
    receipts = {a: read(HERE / (a + "_receipt.json")) for a in ("r81", "r82", "r83")}
    cat = read(HERE / "catalog_results.json")
    left = cat["by_source"]["enveda-180"]["two_energies"]
    nat = cat["by_source"]["enveda-np-examples"]["two_energies"]
    avg, dif = cat["all"]["two_energies"], cat["all"]["delta"]
    r81 = receipts["r81"]["internal_isomers"]
    r82 = receipts["r82"]["internal_isomers"]
    r83 = receipts["r83"]["internal_isomers"]
    phase = read(R80 / "state.json")["phase"]
    lines = [
        "CASMI 2026 · R81 a R84 · Resultados de los experimentos en paralelo",
        "",
        "Prueba de catálogo con masa medida · 301 moléculas de desarrollo",
        f"Por popularidad el MRR@25 fue {cat['all']['baseline_mrr25']:.5f}. Con el promedio de las dos energías fue {avg['mrr25']:.5f}.",
        f"El incremento emparejado fue {avg['delta']:+.5f}, con IC del 97,5 % por esqueleto [{avg['ci97_5'][0]:+.5f}, {avg['ci97_5'][1]:+.5f}].",
        f"El cambio espectral 60 menos 40 eV dio {dif['mrr25']:.5f}. Intercambiar los pares entre moléculas dio {cat['all']['swapped']['mrr25']:.5f}.",
        f"El resultado incluye {cat['all']['matched']} consultas con un par y un donante admisibles. El catálogo contuvo {cat['all']['catalog_contains_target']} de las 301 respuestas.",
        f"En Enveda-180 entraron {left['entered25']} respuestas nuevas al top 25 y salieron {left['dropped25']}. Se ganaron {left['first_gained']} primeros puestos y se perdieron {left['first_lost']}.",
        f"En productos naturales se ganaron {nat['first_gained']} primeros puestos y se perdieron {nat['first_lost']}. El cambio de MRR en esa fuente fue {nat['delta']:+.5f}.",
        "",
        "Entrenamientos privados en T4 · Validación interna en esqueletos separados",
        f"R81. Aductos registrados. Ajuste en {receipts['r81']['fit']} estructuras. En {r81['queries']} consultas con isómeros y aducto informativo, MRR@25 {r81['mrr25']:.5f}, azar {r81['random_mrr25']:.5f}.",
        f"R82. Respuesta de 40 a 60 eV. Ajuste en {receipts['r82']['fit']} estructuras con pares limpios. En {r82['queries']} consultas con isómeros, MRR@25 {r82['mrr25']:.5f}, azar {r82['random_mrr25']:.5f}.",
        f"R83. En esas mismas {r82['queries']} consultas, 40 eV obtuvo {r83['low']['mrr25']:.5f} y 60 eV obtuvo {r83['high']['mrr25']:.5f}. El promedio de ambas puntuaciones alcanzó {r83['average']['mrr25']:.5f}.",
        "En esta validación se conocía la fórmula y los candidatos eran otros isómeros de la misma biblioteca. El diagnóstico de catálogo utilizó únicamente masa y espectros para buscar candidatos.",
        "",
        "Comparación emparejada con V589 · 500 consultas, incluidas 199 reservadas",
    ]
    replay = HERE / "r84_catalog_development.json"
    if replay.exists():
        checked = read(replay)
        full = checked["all"]["genuine"]
        natural = checked["by_source"]["enveda-np-examples"]["genuine"]
        at = lines.index("Entrenamientos privados en T4 · Validación interna en esqueletos separados")
        lines[at:at] = [
            "R84 en el mismo catálogo de desarrollo · Conserva el primer puesto",
            f"Insertar la candidata respaldada por ambas energías en el segundo puesto obtuvo {full['mrr25']:.5f}. Se conservaron los {checked['all']['top1']} primeros puestos correctos.",
            f"Entraron {full['entered25']} estructuras correctas al top 25 y salieron {full['dropped25']}. El control intercambiado obtuvo {checked['all']['swapped']['mrr25']:.5f}.",
            f"En productos naturales hubo {natural['worsened']} respuestas que descendieron de posición. El cambio de MRR fue {natural['delta']:+.5f}.",
            "La regla se formuló después de observar el ensayo de catálogo. La reserva de V589 aporta la comparación prospectiva.",
            "",
        ]
    for arm, name in [("r81", "R81, promoción por aductos"), ("r82", "R82, promoción por diferencia de energías"),
                      ("r83", "R83, promoción con dos modelos de energía fija"), ("r84", "R84, inserción en segundo puesto")]:
        path = HERE / (arm + "_results.json")
        if not path.exists():
            lines.append(f"{name}. Pendiente de puntuar sobre las listas cerradas de V589.")
            continue
        g = read(path)
        if arm == "r83":
            x = g["reserve"]["average"]
            lines.append(f"{name}. Reserva MRR@25 {x['mrr25']:.5f}, cambio {x['delta_vs_v589']:+.5f}. Se ganaron {x['gained_top1']} y perdieron {x['lost_top1']} primeros puestos.")
        else:
            x = g["reserve"]["genuine"]
            ok = g.get("adopt", g.get("meets_threshold"))
            lines.append(f"{name}. Reserva MRR@25 {x['mrr25']:.5f}, cambio {x['delta']:+.5f}, IC del 97,5 % [{x['ci97_5'][0]:+.5f}, {x['ci97_5'][1]:+.5f}]. Criterio de avance {'cumplido' if ok else 'no alcanzado'}.")
    lines += [
        f"Último estado local de R80 · {phase}.",
        "R84 mantiene el líder en todas las consultas. Evalúa la inserción de una estructura ausente cuando ambas energías la prefieren y su promedio supera a las estructuras de V589.",
        "R81/R82 son las hipótesis primarias. R83 es el control por energía individual. R84 se definió después del diagnóstico de desarrollo y antes de disponer de la salida V589.",
        "El panel mezcla por igual Enveda-180 y productos naturales. Se desconoce la mezcla del test privado. Los pesos públicos de V589 pueden tener exposición previa.",
        "Los umbrales, controles y criterios completos están en PROTOCOL.txt, R83.txt, CATALOGO.txt y R84.txt. Estos experimentos no midieron el leaderboard.",
    ]
    target = HERE / "RESULTS.txt"
    body = "\n".join(lines) + "\n"
    if not target.exists() or target.read_text(encoding="utf-8") != body:
        temporary = target.with_suffix(".txt.tmp")
        temporary.write_text(body, encoding="utf-8", newline="\n")
        os.replace(temporary, target)


def append_status(marker, sentence):
    path = HERE.parent / "STATUS.txt"
    if marker not in path.read_text(encoding="utf-8"):
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with path.open("a", encoding="utf-8", newline="\n") as out:
            out.write(f"\n{now} {marker} {sentence} Ver experiments/r81_r82_parallel/RESULTS.txt.\n")


def main():
    results()
    append_status("R81-R84 ENTRENAMIENTOS Y CATÁLOGO.",
                  "R81, R82 y los dos controles R83 terminaron en tres sesiones privadas T4. Desarrollo ciego por masa, 301 consultas. MRR@25 por popularidad 0,47157, diferencia de energías 0,46592, promedio de ambas 0,52021 y control intercambiado 0,41480. La media recuperó 22 fuera del top 25 en Enveda-180 y desplazó 20 líderes correctos en naturales. Se congeló R84 conservando el líder antes de obtener V589. Cero envíos.")
    if (HERE / "r84_catalog_development.json").exists():
        append_status("R84 CATÁLOGO DE DESARROLLO.", "La inserción en segundo puesto obtuvo 0,50601 frente a 0,47157 por popularidad y 0,46917 al intercambiar los espectros. Conservó 119 líderes correctos, recuperó 22 respuestas fuera del top 25 en Enveda-180 y perdió dos en ese top. En naturales descendieron cuatro respuestas y el cambio MRR fue -0,00312. Los pesos y las decisiones para V589 están fijados antes de recibir sus listas.")
    if sys.argv[1:] == ["render"]:
        return
    from follow import record
    from protected import evaluate
    base = R80_CACHE / "remote_v1/r80_blind_rankings.csv"
    while True:
        if base.exists() and (base.parent / "r80_lock.json").exists() and (HERE / "r84_catalog_lock.json").exists() and not (HERE / "r84_results.json").exists():
            record("r84", "SCORING")
            with threadpool_limits(limits=2):
                g = evaluate(base)
            record("r84", "EVALUATED", reserve_delta=g["reserve"]["genuine"]["delta"])
        results()
        if all((HERE / (arm + "_results.json")).exists() for arm in ("r81", "r82", "r83", "r84")):
            delta = [read(HERE / (arm + "_results.json"))["reserve"]["genuine"]["delta"] for arm in ("r81", "r82", "r84")]
            append_status("R81-R84 COMPARACIÓN V589 CERRADA.", f"Reserva N=199. Cambio MRR@25 R81 {delta[0]:+.5f}, R82 {delta[1]:+.5f}, R84 {delta[2]:+.5f}. Se completó también la ablación R83. Cero envíos.")
            return
        phase = read(R80 / "state.json")["phase"]
        if phase in {"ERROR", "CANCELLED", "CANCELED", "FOLLOWUP_ERROR"} and not base.exists():
            record("r84", "BASELINE_REQUIRES_RECOVERY", baseline=phase)
            return
        if not (HERE / "r84_results.json").exists():
            record("r84", "WAITING_FOR_V589")
        time.sleep(55)


if __name__ == "__main__":
    main()
