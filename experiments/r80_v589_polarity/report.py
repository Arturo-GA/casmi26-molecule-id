"""Write a short experiment record from the observed state and locked measurements."""
import json
from prepare import EXP, HERE


def write_report(phase, version):
    panel = json.loads((HERE/"panel.json").read_bytes())
    lines = [
        "R80. ¿Puede la polaridad negativa corregir el primer puesto de V589?",
        "",
        f"Estado registrado: {phase}. Notebook privado de Kaggle, versión {version}.",
        "https://www.kaggle.com/code/jarturo/casmi26-r80-v589-polarity-baseline",
        f"Panel de {panel['identities']} moléculas, {panel['scaffolds']} esqueletos y {panel['spectra']} espectros.",
        "187 moléculas tienen protonación y desprotonación medidas. Tras la limpieza,",
        "173 admiten el comparador y 148 tienen un control negativo intercambiable.",
        "Se reservaron 199 moléculas en 173 esqueletos para el contraste interno.",
        "COCONUT acredita 249 estructuras y PubChem confirma 243 adicionales con",
        "la misma clave de la métrica. Se excluye la vía de recuperación interna",
        "basada exclusivamente en el train para las otras ocho identidades.",
        "Las 500 identidades y sus alias se excluyen de las bibliotecas espectrales.",
        "Los pesos públicos pueden tener exposición previa a estas moléculas.",
        "",
    ]
    if (HERE/"recovery_v1.json").is_file():
        rec = json.loads((HERE/"recovery_v1.json").read_bytes())
        lines.extend([
            f"Kaggle conservó los rankings de {rec['processed']} consultas y terminó con el error {rec['remote_error']}.",
            f"V589 omitió su búsqueda adicional de candidatas al superar el límite nativo de {rec['native_guard_hours']} horas.",
            f"Se completó la última capa con los espectros y las exclusiones originales. ExtLib promovió {rec['external']['promoted']} listas.",
            "recovery_v1.json identifica el código, los archivos verificados y las dos bibliotecas externas.", ""])
    if (HERE/"headroom.json").is_file():
        head = json.loads((HERE/"headroom.json").read_bytes())
        g = head["all"]
        lines.extend([f"V589 en el panel: MRR@25 {g['mrr25']:.5f}, top 1 {g['rank1']}/500.",
                      f"Puestos 2–5: {g['rank2_5']}. Puestos 6–25: {g['rank6_25']}. Fuera de 25: {g['absent25']}.",
                      f"La regla puede rescatar {g['promotable']} primeros puestos y puede desplazar {g['possible_top1_losses']} correctos.",
                      f"Mejora máxima si todos los desempates fueran perfectos: +{g['max_gain']:.5f}.",
                      "El techo describe el panel local. Objetivo de decisión previamente fijado: +0,013.", ""])
        if not head["test_signal"]:
            lines.append("Se cierra esta prueba porque su margen máximo es inferior al objetivo.")
    else:
        lines.append("Pendiente la salida completa y bloqueada de V589 para medir los puestos y el margen.")
    if (HERE/"correction_results.json").is_file():
        res = json.loads((HERE/"correction_results.json").read_bytes())
        for label, group in [("Todas",res["all"]),("Reserva interna",res["reserve"]),
                             ("Productos naturales",res["by_source"]["enveda-np-examples"])]:
            lo,hi = group["ci95"]["both_minus_v589"]
            lines.extend([f"{label} ({group['n']}). Diferencia frente a V589 {group['both_minus_v589']:+.5f}, IC95 [{lo:+.5f}, {hi:+.5f}].",
                          f"Primeros puestos ganados {group['top1_gained']}, perdidos {group['top1_lost']}.",
                          f"Frente a positivo {group['both_minus_positive']:+.5f}. Frente a negativo permutado {group['both_minus_swapped']:+.5f}."])
        lines.append(f"Contraste con 99 permutaciones: p={res['permutation_p']:.3f}.")
    lines.extend(["", "Inferencia sin envío a la competencia. Reproducibilidad y criterios en PROTOCOL.txt,",
                  "panel.json, catalogue_check.json, SIGNAL.txt y signal_freeze.json."])
    target = HERE/"RESULTS.txt"
    temp = target.with_suffix(".txt.tmp")
    temp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    temp.replace(target)
    if phase in ("CLOSED_BELOW_HEADROOM", "CORRECTION_EVALUATED"):
        status = EXP/"STATUS.txt"
        token = f"R80 v{version} {phase}."
        if token not in status.read_text(encoding="utf-8"):
            with status.open("a",encoding="utf-8") as f:
                f.write(f"\n{token} Panel de 500. MRR de base {g['mrr25']:.5f}. Margen {g['max_gain']:.5f}. "
                        "Ver experiments/r80_v589_polarity/RESULTS.txt.\n")
