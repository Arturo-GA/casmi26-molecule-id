"""Write decisions.json: one decision per idea ID (Spanish), from the bench results of sigbench_20261202.

Verdict words: PASA (criterion met in the bench view named), PARCIAL (one F panel or only P, not the full
criterion), DESCARTADA (null or harmful, or not evaluable for coverage), ARTEFACTO, DUPLICADA, PROCESO, NO APLICA,
NO PROBADA (GPU / downloads not run, with the reason). Numbers: MRR@25 change [IC95] against the view's base.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).parent

D = {}


def put(ids, text):
    for i in ids.split():
        D[i] = text


# ---------------------------------------------------------------------------------------------- passing / partial
put('A15', 'DESCARTADA tras corregir la fuga de ISO+ (3-dic): en ISO+r fr_llr P -0.0041 [-0.0155,+0.0067], '
           'F1 +0.0001, F2 +0.0015 (ns); como rasgo de la base ISO+r P +0.0113 (ns), F1 -0.0035. El PASA anterior '
           '(P +0.0093 [+0.0004,+0.0196]) se midió sobre la base ISO+ contaminada por el NP-likeness del pool.')
put('A13', 'PARCIAL (solo F2) tras corregir la fuga de ISO+ (3-dic): en ISO+r bt_llr P -0.0022 [-0.0143,+0.0107], '
           'F1 +0.0013, F2 +0.0103 [+0.0036,+0.0174], todo +0.0045*; como rasgo de ISO+r P +0.0067 (ns). bt_nb ISO+r '
           'F2 +0.0142*, todo +0.0056*, P -0.0138 (ns). El PASA anterior (P +0.0107 [+0.0004,+0.0231]) se midió sobre '
           'la base ISO+ contaminada. Como capa solo por rango empeora (keep0) o es nula. Versión aprendida A13b: '
           'ISO+r F2 +0.0081*, P -0.0064 (ns). Ayuda a librerías públicas (F2), no a los productos naturales (P).')
put('A05', 'PARCIAL (solo F2): w2_a05_tanx F2 +0.0050*, w2_ana_tan F2 +0.0041*; P no significativo; w2_a05_tan '
           'P -0.0071 (significativo). DESCARTADA para el test de productos naturales.')
put('B17', 'PARCIAL (solo F2): w2_b17_tan F2 +0.0045*, P +0.0011 (ns). DESCARTADA para el test de productos naturales.')
put('C10', 'ARTEFACTO / DESCARTADA. mx_seen dio ISO+ P +0.133 y TOP P +0.011 sin pérdidas porque el FPNet fold-safe '
           'nunca vio la respuesta. En el test real la clase 1 sí está en train. Con la respuesta de S1 marcada como '
           'vista y compuerta por fuerza de librería (lib_max < 0,667, lam 0,5), P-S2 +0.0042 [+0.0001,+0.0103] '
           'y P-S1 -0.0091 [-0.0177,-0.0023]; LB esperado 0,16*S1 + 0,45*S2 = +0.0005. El refuerzo de memorización '
           'del FPNet en la base es ~0 (z de la base a Tanimoto igual).')
# ---------------------------------------------------------------------------------------------- discarded W1
put('A11', 'DESCARTADA: ch_nloss ISO+ P +0.0031 (ns), TOP F2 -0.0020 (significativo).')
put('A16', 'DESCARTADA: fr_excl ISO P -0.0048 (significativo), ISO+ nula.')
put('A17', 'DESCARTADA: fp_learn nula en todas las vistas (ISO+ P +0.0005).')
put('B03', 'DESCARTADA: fp_hubz ISO+ P -0.0070 (significativo); solo TOP F2 +0.0032*.')
put('B04', 'DESCARTADA: fr_xcorr nula en z-blend; como rasgo de la base P -0.0125 (significativo).')
put('B05', 'DESCARTADA: fr_bin ISO P -0.0050 y TOP F2 -0.0037 (significativos).')
put('B14', 'DESCARTADA: fr_ladder nula (ISO+ P -0.0014).')
put('B15', 'DESCARTADA: fr_idfw ISO+ P -0.0082 e ISO P -0.0249 (significativos); fr_idfc nula.')
put('B19 E15', 'DESCARTADA: ch_glyco nula (ISO+ P -0.0028, ns).')
put('C02', 'DESCARTADA: fp_hubmu nula.')
put('D13', 'DESCARTADA: fp_viewdis nula (ISO+ P -0.0032, ns).')
put('E07', 'DESCARTADA: ch_dehyd nula; ch_water F2 -0.0014 (significativo).')
put('E09', 'DESCARTADA: ch_radical nula.')
put('E10', 'DESCARTADA: ch_ladder F2 -0.0022 (significativo).')
put('E11', 'DESCARTADA: ch_ortho ISO P -0.0093 (significativo).')
put('E16', 'DESCARTADA: ch_quinic sin efecto (casi sin consultas con ésteres quínicos isómeros).')
put('E17', 'DESCARTADA: ch_sulf sin casos en el banco.')
# ---------------------------------------------------------------------------------------------- discarded rankers
put('B13', 'DESCARTADA: relevancia graduada P -0.0203 [-0.0402,-0.0005].')
put('C16', 'DESCARTADA: promedio de rangos P -0.1312 (significativo).')
put('C17 C23', 'DESCARTADA: selección de ensambles todo -0.0030 (significativo).')
put('D01', 'DESCARTADA: LambdaMART truncado a 5, P -0.0043 (ns).')
put('D02', 'DESCARTADA: XE-NDCG P -0.0538 (significativo).')
put('D03', 'DESCARTADA: LTR sensible al riesgo F2 -0.0055 (significativo).')
put('D04', 'DESCARTADA: negativos difíciles F2 -0.0118 (significativo).')
put('D08', 'DESCARTADA: fusión bayesiana por rango P -0.0803 (significativo).')
put('B01', 'DESCARTADA: autoentrenamiento en P +0.0057 (ns).')
put('C09', 'DESCARTADA: etapa dúo top 3, todo -0.0015 (ns).')
put('C13', 'DESCARTADA: ponderar por calidad P -0.0093 (ns).')
put('C14', 'DESCARTADA: filtro de rasgos con deriva P -0.0185 (significativo).')
put('C15 D17', 'DESCARTADA: pesos adversariales P -0.0089 (ns).')
put('C21', 'DESCARTADA: rasgos listwise P +0.0052 (ns), F2 +0.0032 (ns).')
# ---------------------------------------------------------------------------------------------- discarded wave 2
put('B12 C11', 'DESCARTADA: mx_stab nula (ISO+ P -0.0021).')
put('B18', 'DESCARTADA: bt_both / bt_major ISO+ P +0.0049 (ns).')
put('B24', 'DESCARTADA: mx_med ISO+ P -0.0295 y mx_min -0.0141 (significativos).')
put('D22', 'DESCARTADA: prior PU F1 -0.0025 y F2 -0.0036 (significativos).')
put('E01', 'DESCARTADA: cobertura 1 % (aductos de cloruro), efecto nulo.')
put('E02', 'DESCARTADA: cobertura 9 % (formiato), efecto nulo.')
put('E03', 'DESCARTADA (proxy CPU): acidez/basicidad SMARTS w2_acid/w2_basic nulas en ISO+ (P -0.0057 ns); la GNN de '
           'acidez en fase gas no se entrenó porque el canal de aductos (E01/E02) no mostró efecto.')
put('E04', 'DESCARTADA: cobertura 5 % (amonio), todo -0.0008 (significativo).')
put('E05', 'DESCARTADA: w2_na / w2_chel nulas (cobertura 9 %).')
put('E12', 'DESCARTADA por cobertura: iones RDA en 2 % de los candidatos; AUC misma fórmula 0,677 pero ISO+ P +0.0003 (ns).')
put('E13', 'DESCARTADA por cobertura: fl_glyc en 1 % de los candidatos; AUC misma fórmula 0,718, ISO+ P +0.0016 '
           '[+0.0000,+0.0038] con 3/0 rescates; sin F. Química coherente pero sin evidencia suficiente.')
put('E14', 'DESCARTADA por cobertura: 16 consultas ISO con >=2 diglicósidos de flavonoide; no se ajustó señal.')
put('E24', 'DESCARTADA: tipicidad de entornos ISO P -0.0219 (w2_env_rare, significativo).')
put('A21 E22', 'NO APLICA: la consistencia taxonómica requiere el organismo de origen, que el test no trae; LOTUS '
               'exigiría además una descarga no autorizada.')
# ---------------------------------------------------------------------------------------------- duplicates
put('A03', 'DUPLICADA: cubierta por analog_gen/analog_core público (36 ediciones, <= 2 pasos).')
put('A04 C05', 'DUPLICADA: la unicidad a nivel de test ya está en UNIQ 1.1 del 0.520.')
put('A12 C04', 'DUPLICADA: familias NPC/ChemOnt probadas en R13/R14 sin ganancia.')
put('B02', 'DUPLICADA: la base ya tiene fz_grp_gap, ap_gap y lib_gap.')
put('B09', 'DUPLICADA: orden de CE probado en R1/R2/R5/R24 sin ganancia establecida.')
put('C01', 'DUPLICADA: equivale a la propagación por análogos (canal A) y a A01.')
put('C03', 'DUPLICADA: el 0.520 ya protege aciertos de librería (lib_max >= 0,87-0,90); ver también C10.')
put('D06 D09 D11', 'DUPLICADA: cubierta por las pruebas de fusión D08/C16/C17 (todas negativas).')
put('D07', 'DUPLICADA: parecida a NPF (familias desde ejemplos).')
put('D18', 'DUPLICADA: la base ya mezcla FPNet (paramétrico) y análogos (kNN).')
put('D19', 'DUPLICADA: agregación de vistas probada en R44-R51.')
put('D21', 'DUPLICADA: para MRR basta ordenar por probabilidad; deduplicación probada en B0-E00.')
put('E06', 'DUPLICADA: APRIOR del 0.520 ya modela aducto/polaridad desde SMARTS ácidos/básicos.')
# ---------------------------------------------------------------------------------------------- process / n.a.
put('A19 D12 D15 D16', 'PROCESO: compuerta de confianza, no señal; queda para decidir cuándo aplicar una señal '
                       'aprobada (por ejemplo bt_llr solo dentro de la fórmula del líder).')
put('C18', 'PROCESO: recomendado para los dos envíos finales (uno conservador y otro con señales nuevas).')
put('C19', 'PROCESO: aplicado; el criterio exige IC95 > 0 en el banco y el LB solo confirma (ruido ~ +-0,016).')
put('C20', 'PROCESO: aplicado en la simulación de C10 con la mezcla de clases 16/45/39.')
put('C24', 'PROCESO: el banco usa pliegues por grupo de identidad; los pliegues por andamio quedan como diagnóstico.')
put('D05 D14', 'PROCESO: afecta a la clase 3 (respuesta ausente del pool); el banco no tiene clase 3.')
put('D10', 'PROCESO: cambia la calibración entre consultas, no el orden dentro de la lista.')
put('A07', 'NO APLICA: el test ya agrupa los espectros por molecule_id.')
put('B20 E18', 'NO APLICA: casi no hay lípidos en el test de productos naturales.')
put('E08', 'NO APLICA: química cuántica fuera del plazo.')

# ---------------------------------------------------------------------------------------------- transductive (P)
put('A06', 'PASA-P solo en TOP: voto por andamio entre consultas del test, SX-TOP +0.0061 [+0.0009,+0.0126] 5/4 y '
           'S2-TOP +0.0072 [+0.0011,+0.0151] 5/4; en ISO nula (SX +0.0021, S2 -0.0029). Evidencia solo en P y con '
           'pocos rescates; los errores del 0.520 son casi todos dentro de la fórmula (R76: 22/23), donde no aporta.')
put('A01 C07', 'DESCARTADA: consenso con incógnitas del test, SX-TOP +0.0036 (ns), S2-ISO -0.0048 [-0.0117,-0.0001].')
put('A02 D20', 'DESCARTADA: inferencia conjunta tipo ZODIAC (corregida), SX-TOP +0.0037 [-0.0012,+0.0099], '
               'S2-TOP +0.0041 [-0.0005,+0.0107], ISO nula.')
put('B16', 'DESCARTADA: clústeres de consultas del test, SX-TOP +0.0047 [-0.0009,+0.0127], S2 nula.')
put('C06', 'DESCARTADA: seudoetiquetas del test a la galería, SX-TOP -0.0093 [-0.0191,-0.0003].')
put('C22', 'DESCARTADA: frecuencia de parientes en el top 3 de otras consultas, S2-TOP -0.0080 [-0.0161,-0.0001], '
           'SX-TOP -0.0020; ISO +0.0023/+0.0054 (ns).')
put('E21', 'DUPLICADA / DESCARTADA: la propagación por vecinos (tr_n1c) da SX-ISO +0.0060 [+0.0007,+0.0127] pero '
           'replica el componente N1C del 0.520 y empeora en S2-TOP (-0.0002, significativo); tr_a01 nula.')

put('A09', 'DESCARTADA: Spec2Vec aproximado con LSA (716 436 espectros de librería, 128 dimensiones); AUC misma '
           'fórmula 0,85 pero sin complementariedad: ISO P +0.0084 (ns), ISO+ -0.0009, TOP nula; s2v_max F2-S1 '
           '-0.0050 (significativo); como rasgo de la base, nulo.')
# ---------------------------------------------------------------------------------------------- GPU / downloads
put('A23', 'NO PROBADA en GPU: su proxy CPU (A13b, modelo aprendido de ruptura con entorno del enlace) no mejoró a la '
           'tabla por tipo de enlace en P; con ~100 mil pares de entrenamiento una GNN difícilmente cambie la conclusión.')
put('A22', 'NO PROBADA: los pesos públicos de MARASON se entrenaron con NIST (prohibido) y el 0.520 ya tiene la capa '
           'ICE+GL de modelos directos con pesos de MassSpecGym.')
put('B06 B08 B21 B22', 'NO PROBADA: comparaciones con espectros predichos; el 0.520 ya las usa con ICE+GL (ICEBERG + '
                       'GLACIER, pesos MassSpecGym). Probar rasgos extra exige correr ICEBERG sobre el banco (GPU y '
                       'descarga de pesos, no autorizada en esta sesión).')
put('B07', 'NO PROBADA: calibrar la CE del predictor requiere espectros predichos; el orden de CE (B09) ya fue negativo.')
put('B10', 'NO APLICA: la deconvolución de espectros quiméricos no corresponde a espectros MS/MS de una sola molécula.')
put('A08', 'NO PROBADA en GPU: los proxies del canal de análogos (A09 LSA, A05/B17) no mejoran P; MS2DeepScore exige '
           'además descargar pesos.')
put('A10', 'DESCARTADA por proxy: los motivos aportan subestructuras que ya predice FPNet; el puntuador aprendido '
           'huella-espectro (A17) fue nulo.')
put('A18', 'NO PROBADA: requiere árboles de fragmentación de SIRIUS (no disponibles sin conexión) y el canal de '
           'análogos no mostró ganancia en P.')
put('A20', 'NO APLICA: los decodificadores públicos tipo MSNovelist se entrenaron con NIST (prohibido).')
put('A24', 'NO PROBADA: generación de isómeros vecinos para la clase 3; el banco no tiene clase 3.')
put('B11', 'NO PROBADA: no hay un generador espectro->SMILES permitido disponible sin conexión.')
put('B23', 'NO PROBADA: preentrenamiento simulado->real fuera del plazo (R32-R39 ya probaron preentrenamiento propio).')
put('C08', 'DESCARTADA por proxy: los rasgos listwise (C21) fueron nulos y XE-NDCG (D02) empeoró.')
put('C12', 'DESCARTADA por proxy: el autoentrenamiento en P (B01) fue nulo.')
put('E20', 'NO PROBADA: ALFABET requiere descarga; el entorno del enlace aprendido (A13b) no mejoró a la tabla.')
put('E23', 'DESCARTADA por proxy: los priors de química existente (entornos E24, PU D22) empeoran; un modelo de '
           'lenguaje químico entrenado sobre la misma química comparte esa limitación.')

put('A14 E19', 'DESCARTADA como señal aparte: la tolerancia de +-1 H del motor ya captura el reordenamiento de '
               'hidrógeno. Sensibilidad de bt_llr en ISO+: +-0 H (masa exacta) sin efecto (lam 0); +-1 H P +0.0107*, '
               'F2 +0.0112*; +-2 H P +0.0110 [+0.0007,+0.0224], F2 +0.0059 [+0.0000,+0.0124], todo +0.0035*. '
               'Ampliar a +-2 H no mejora.')

PENDING = {}


# ---- F: ideas of the 3-dic round (sección 8 de RESULTS.txt)
put('F01', 'PARCIAL robusta (solo F2): K01 en ISO+r P +0.0091 [-0.0056,+0.0243], F2 +0.0105 [+0.0050,+0.0165], todo '
           '+0.0048*; F2 se mantiene en x95/x90/xs90/xiso/xP/resid y con solo candidatos de train; el control barajado da 0 '
           'y la cercanía a la librería (kn_ntan, kn_n5) ~0. TOP xiso P-S1 +0.0237*. Como capa por rango no aporta '
           '(Δ entre -0.0025 y +0.0041, casi todos ns): no se despliega sola; entra en el paquete F03.')
put('F02', 'DESCARTADA: k2_score ISO+r P -0.0081 [-0.0161,-0.0012], todo -0.0029*; como rasgo de la base F1 -0.0051*.')
put('F03', 'PASA, SEÑAL FUERTE en ISO+r (vista primaria, isómeros): BUN2 (bt_llr, bt_nb, btml_nb, fr_llr, fr_prec1, '
           'kn_w4, kn_max, kx_xiso) como rasgos de la base: P +0.0392 [+0.0177,+0.0637], F2 +0.0204*, todo +0.0137*; con 4 '
           'parejas de semillas P +0.023 a +0.044 y todo +0.010 a +0.016; controles nulos P <= +0.0055. BUN1 (sin K01) '
           'P +0.0257*, todo +0.0102*; BUN4 (mínimo desplegable) P +0.0259*, todo +0.0086*. Como etapa 2 sobre una lista '
           'ya ordenada pierde P (F2 se mantiene); dentro de un re-ranker del top-30 sin rasgos de librería todo +0.003 a '
           '+0.004*. Capa de isómeros tipo celda 36 (rerank_multi, top 25): sin compuerta, con compuerta por consulta y con '
           'puntaje continuo FALLAN por la clase 1 (P-S1 -0.010* a -0.19*); protegiendo al líder de librería del grupo '
           '(brecha >= 0.05) PASA la regla fijada antes de correr: mezcla de clases de P +0.0213 [+0.0008,+0.0412] sobre '
           'la base sin librería, +0.0002 sobre la base con librería, P-S1 -0.033*; indicio a confirmar (la brecha en P se '
           'miró antes); réplica con otras semillas del ranker: B +0.0233*, +0.0176 ns; A +0.0002. Ablación: ningún grupo (K01, BT, FR) sobra. Con los rasgos de '
           'librería en el ranker de isómeros (Enmienda 16) no hay ganancia sobre la base con librería (+0.0007 '
           '[-0.0038,+0.0066]); la configuración de mejor peor caso en F (lam 2, gap 0.05; Enmienda 17) se replica con '
           'otras semillas: A +0.001, B +0.057*. Variante del 0.520 construida en local (submissions/isolayer_0520), sin '
           'subir. Solapamiento con ICE+GL (Enmienda 14): COMPLEMENTARIO, conserva el 76 % de su incremento después de la '
           'fusión del 0.520 (todo +0.0106 [+0.0061,+0.0154]; 51 % con la base continua); en F1, el panel limpio, no gana '
           'ni antes ni después. Capa después de ICE+GL (Enmienda 18): PASA, base B P-S2 +0.0726*, F1-S2 +0.0127*; base A '
           'sin daño (P-S2 +0.0062 ns, F1-S2 +0.0007 ns); conserva el 83-97 % de la ganancia. Cobertura parcial como en el '
           '0.520 real (Enmienda 20, M2): sin daño, mezcla de P +0.0005 (A, ns) y +0.0197* (B). Dataset privado '
           'jarturo/casmi26-isolayer creado; humo completo en Kaggle CPU con la imagen del 0.520: estado ok, 40/40 '
           'moléculas, réplica local bit a bit en listas, IR2L y señales (<= 9e-16). Ruta GPU verificada en Runpod '
           '(Enmienda 21, RTX 2000 Ada, US$0.21): la celda en modo de puntuación procesa las 400 moléculas del test visible '
           'en 369 s reutilizando la caché de espectros; con la misma semilla de hash, GPU y CPU coinciden <= 1.5e-5; el '
           'adducto de los espectros fusionados con empate dependía de la semilla del proceso (~1 % de las moléculas) y la '
           'celda fija PYTHONHASHSEED=0. Falta el envío (requiere aprobación de Arturo; GPU desde el 5-dic 00:00 UTC).')


def main():
    import triage
    ids = list(triage.T)
    miss = [i for i in ids if i not in D]
    out = {i: D.get(i, PENDING.get(i, 'pendiente')) for i in ids}
    json.dump(out, open(HERE / 'decisions.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'decisions.json: {len(ids)} ideas, {len(miss)} pendientes: {" ".join(miss)}')


if __name__ == '__main__':
    main()
