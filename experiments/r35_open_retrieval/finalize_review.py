"""Record reviewed conclusions without rewriting frozen primary results."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from r35_common import *

def main():
    audit=read(HERE/'checks/completed_metrics_audit.json');assert audit['status']=='PASS'
    result=read(HERE/'RESULTS.json');post=read(HERE/'POSTHOC_COMPOSITION.json')
    assert audit['raw_results_sha256']==sha(HERE/'RESULTS.json')
    main=result['panels']['development']['union']['20'];delta=main['pretrained_paired_deltas']['scratch']['mrr25']
    c=post['arms']['pretrained']['counts']
    assert c['catalog_absent']+c['outside_window']+c['operational_first']+c['wrong_only_same_formula_predecessors']+c['wrong_any_other_formula_predecessor']==4096
    reviewed='''R35 — evaluacion completada y metricas auditadas; resultado positivo en desarrollo

La ventaja del preentrenamiento R33 se conserva al buscar por masa/aducto sin
proporcionar la formula de la consulta. No hubo entrenamiento nuevo en R35.
Se reutilizaron logits GPU R34, se normalizo un catalogo publico y se evaluaron
rankings. Ejecucion:3-nov14:30 a22:29Peru,7h59m; catalogo7h49m, resto~10min.

Catalogo:725059 representaciones,707716 identidades de metrica;273282 identidades
de train publico y460120 de COCONUT, con solapamiento. Publico train + COCONUT,
ventana principal20ppm del precursor observado, dos vistas por consulta.
Panel4096identidades de desarrollo ya observado; mediana179candidatas por consulta.

Resultados primarios incondicionales, con esperanza uniforme en empates:
                         MRR25    Top1       Top3       Recall25
R34 preentrenado          0.33702  18.9414%   39.3742%   84.0465%
R34 desde cero           0.18916   8.1857%   20.8277%   67.1519%
Solo adquisicion         0.07993   3.3734%    7.8931%   35.3893%
Solo distancia de masa   0.15260   7.3513%   15.6751%   55.5744%
Prior de huellas         0.05318   2.1305%    4.8272%   26.3011%

DeltaMRR preentrenado-desde cero:+0.14786,IC95[+0.13913,+0.15654],bootstrap5000
por scaffold. Mismo presupuesto supervisado R34; R33 agrega4h29preentrenamiento,
por tanto no es comparacion de igual computo total. Desempate operativo por clave:
780/4096 Top1 preentrenado (19.04297%) frente338/4096 (8.25195%) desde cero.
No confundir esa cuenta entera con las metricas primarias ajustadas por empates.

Controles: en342intercambios de espectros, MRRpreentrenado0.32309->0.04075;
el control de adquisicion no cambia. Respalda uso del contenido espectral.
Raros129:preentrenadoMRR0.56676 frente0.51437scratch y0.53288adquisicion.
Delta frente adquisicion:+0.03389,IC95[-0.02802,+0.09563]: NO demuestra mejora
especifica robusta en raros. Cercanos258:MRR0.27633 vs0.15410scratch;
no es el mismo subconjunto de56del informe cerrado R34.

Sensibilidad predefinida, sin adoptar el mejor peso:10ppm MRR0.40253 y
Top1 24.5750%;30ppm MRR0.29364. A10ppm quedan13respuestas fuera de ventana,
a20/30ppm una. Es indicio de perdida por rivales adicionales, no motivo para
cambiar silenciosamente el protocolo ni seleccionar tolerancia con desarrollo.

COBERTURA Y LIMITES
El catalogo union contiene las4096respuestas porque son estructuras del train
publico; no se insertaron por consulta ni se uso formula gold en el buscador.
R32 ya habia preseleccionado consultas usando error de masa derivado de formula;
la cobertura4095/4096 no demuestra una recuperacion generalizable. Una consulta
con precursor problematico permanece contada como fallo. El gate>=0.60 es trivial
en este panel y no se usara como evidencia a favor de la recuperacion.
COCONUT solo contiene222/4096respuestas (5.42%), todas tambien de train. Por
ello no es confirmacion en estructuras ausentes de train. Auditoria externa
preliminar estimaba218; el catalogo final por clave canonica da222. El conteo
directo por inchikey14 publicado da208; la causa precisa de la diferencia218/222
no se establecio, no atribuirla automaticamente a un unico mecanismo.
Calibracion:ECE10preentrenado1.10puntos; solo52consultas superanconfianza0.5,
42correctas. El80.8%seleccionado no es la precision global ni evidencia de
precision alta a cobertura amplia. Desarrollo ya observado, no confirmacion.

DIAGNOSTICO POSTERIOR, NO PREDICCION CON FORMULA
Con los mismos scores y ventana, se uso la formula verdadera SOLO despues para
explicar errores, sin ajuste de parametros. De4096:780primeras,1fuera de ventana,
856superadas solo por predecesoras de igual formula y2459superadas por al menos
una de otra formula. Asi,74.18%de los3315errores con respuesta en ventana tienen
alguna rival de otra composicion por encima. No significa que corregir formula
resuelva todos: el oraculo recupera802primeros puestos adicionales.
Si se proporcionara formula perfecta, MRRseria0.53672 yTop1 38.4910%, frente
0.40993 y27.1005%desde cero. Esto es un diagnostico privilegiado, NO otro modelo
ni un resultado desplegable. La diferencia entre los dos modelos sigue positiva.
Se detectaron42representaciones isotopicas entre candidatas evaluadas en61consultas;
ninguna clave admitida mezclo formulas distintas dentro de la misma ventana.
No se cambiaron filtros para mejorar esta corrida; auditar isotopos en siguiente fase.

VERIFICACION
Reproduccion independiente propia:108pins,258048rankings,3570agregaciones,
27intervalos por cluster y10calibradores. PASS. Auditoria previa sin respuestas:
1920rankings reales con filtrado exhaustivo y suma independiente de bits, PASS.
No equivale a revision externa de las metricas; Claude audito catalogo/metodo
sin leer resultados. Un primer intento del auditor posterior se detuvo tras
detectar descompresion repetida innecesaria; se corrigio solo el auditor y se
conservo el intento. Ningun resultado cientifico ni protocolo congelado cambio.

Estado final: no hay entrenamiento activo, submission, nuevo experimento ni
automatizacion. ReservasR32/R27fold0/R21R22 sin abrir. GPU libre.
Falta medir incremento sobre la base publica fuerte0.479; estos numeros no son
un score Kaggle ni evidencia suficiente de medalla.
'''
    (HERE/'REVIEWED_RESULTS.txt').write_text(reviewed,encoding='utf8')
    next_steps='''Siguiente paso propuesto trasR35 — no iniciado

Priorizar un ensayo corto con las cabezas de composicion ya entrenadas R34.
Usar conteos previstos de los12elementos para puntuar compatibilidad de formula
de cada candidata y complementar el score de huella. Penalizacion suave, sin
eliminar candidatas mediante conteos inciertos. La formula gold solo para
evaluacion/diagnostico; no como entrada ni filtro del predictor.

Congelar protocolo antes: mismos catalogo, ventana y candidatos R35; escala y
peso elegidos solo en interno. Rival minimo R35preentrenado sin cambios, aporte
de conteos del control de adquisicion y conteos/espectros permutados. Comparar
MRR/Top1/Recall25 y no solo aciertos en un subconjunto favorable. Si no supera
R35 ni al control de adquisicion, no justificar una red mayor con ese resultado.
Reutilizar logits y propiedades guardados: no necesita repetir8hde entrenamiento.
Medir coste antes de lanzar y avisar duracion; no se inicio R36 durante esta revision.

La prueba decisiva posterior sigue siendo aporte incremental sobre0.479 en una
lista comun con exposicion de pesos declarada, alias enmascarados y checkpoints
retenidos donde existan. Conservar las reservas hasta congelar el pipeline.
No invertir primero en ensanchar ventanas: la evidencia actual apunta a muchas
rivales de otra composicion, y a isomeros que siguen dificiles aun con formula.
El catalogo ya construido es reutilizable para estos ensayos.
'''
    (HERE/'NEXT_STEPS.txt').write_text(next_steps,encoding='utf8')
    report=dict(status='COMPLETE_AUDITED_POSITIVE_DEVELOPMENT',utc=utc(),
        raw_results_sha256=sha(HERE/'RESULTS.json'),reviewed_results_sha256=sha(HERE/'REVIEWED_RESULTS.txt'),
        audit_sha256=sha(HERE/'checks/completed_metrics_audit.json'),posthoc_sha256=sha(HERE/'POSTHOC_COMPOSITION.json'),
        next_steps_sha256=sha(HERE/'NEXT_STEPS.txt'),primary_delta_mrr25=delta,
        own_independent_metric_review=True,external_metric_review=False,catalog_coverage_gate_informative=False,
        no_independent_confirmation=True,no_kaggle_score=True,next_experiment_launched=False)
    save(HERE/'COMPLETED_REVIEW.json',report)
    state(report['status'],active_process=False,reviewed_utc=utc(),review_sha256=sha(HERE/'COMPLETED_REVIEW.json'))
    note=(utc()+' R35 COMPLETE_AUDITED_POSITIVE_DEVELOPMENT: actual runtime7h59m, ended3Nov22:29Peru. Catalogue725059representations/707716metricidentities; publictrain+COCONUT. Observeddevelopment4096,20ppm,median179candidates; R34pretrainedMRR.337024/Top1 18.9414%/Top3 39.3742%/Recall25 84.0465%;scratchMRR.189164/Top1 8.1857%/Recall25 67.1519%;acquisitionMRR.079925. DeltaMRR+.147860CI[+.139125,+.156542],same supervised budget not equal totalcompute. Swapped342MRR.323094->.040746;metadataunchanged. Own audit108pins/258048rankings/3570aggregations/27CIs/10calibratorsPASS; prior1920label-free score/filterreplaysPASS. Posthoc formulaoracleMRR.536718/Top1 38.4910%;2459of3315wrong cases have an other-formula predecessor,856onlysameformula;not a deployable result. Unioncoverage4096/4096 andwindow4095/4096 are preselected/knowncatalogue,not generalizablecoverage evidence. COCONUT222/4096 (external preliminary218 unresolved). Rare129not significantlybetter thanacquisition. Notfull0.479comparison/Kaggle/independentconfirmation. Reservesunopened. Noactiveprocess/submission/R36/automation. REVIEWED_RESULTS.txt,NEXT_STEPS.txt,COMPLETED_REVIEW.json saved; recommend cached composition-head test before furthertraining.\n')
    for p in (ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md'):
        with p.open('a',encoding='utf8') as f:f.write('\n\n'+note)
    log('R35_REVIEW_RECORDED',status=report['status'])

if __name__=='__main__':main()
