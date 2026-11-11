"""Record the audited decision without changing frozen experiment artifacts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from probe_common import *

r=read(HERE/'evaluated.json');audit=read(HERE/'checks/results_audit.json')
trained=read(HERE/'readers_trained.json');extracted=read(HERE/'extracted.json');predicted=read(HERE/'predicted.json')
assert audit['status']=='PASS_STRUCTURAL_PROBE_AUDIT'
assert r['gate']=='STRUCTURAL_SIGNAL_GATE_NOT_ESTABLISHED'
assert not (HERE/'COMPLETE.json').exists()
for name,digest in read(HERE/'RUN_FREEZE.json')['files'].items():assert sha(HERE/name)==digest,name
now=utc();a=r['arms'];c=r['comparisons']
labels={'pretrained':'R33 preentrenado + lector','random':'Codificador aleatorio + lector entrenado',
    'acquisition':'Control de adquisicion entrenado + lector','raw_acquisition':'Adquisicion original + lector','frequency_prior':'Frecuencias del conjunto de ajuste'}
rows=[]
for name,label in labels.items():
    v=a[name];q=v['conditional']
    rows.append(f"{label:43s} {v['fp_macro_ap']:.6f}  {v['motif_presence_macro_ap']:.6f}  {q['mrr25']:.6f}  {100*q['top1']:6.2f}%  {100*q['top3']:6.2f}%")
report=f'''R33: prueba estructural de representaciones congeladas
Completada y auditada: {now}
Decision: NO se establece una ventaja estructural del preentrenamiento R33.

El preentrenamiento mejora algunas perdidas medias y supera al control que solo
recibe masa/aducto/instrumento/energia. Sin embargo, no supera a la misma
arquitectura espectral inicial, cuyos pesos permanecen aleatorios. Los lectores
SI se entrenaron en todos los brazos. No son modelos aleatorios sin lector.
No adoptar este checkpoint como una mejora quimica demostrada ni integrarlo en
la base comunitaria con esta evidencia. Tampoco concluir que deep learning no
sirve: esta prueba limita lo que un lector LINEAL extrae de R33 congelado.

Se ajustaron cuatro lectores de 1.348.521 parametros, 30 epocas / 3.840 pasos
cada uno, con las mismas 32.768 moleculas y el mismo orden de minibatches.
4.096 identidades internas eligen checkpoints; otras 4.096 miden desarrollo.
Las particiones de lectores no comparten identidad ni scaffold_group. El
preentrenamiento ya vio las identidades de seleccion interna, no las de
desarrollo. Desarrollo ya intervino en elegir el checkpoint pretext R33;
NO es confirmacion independiente. Una sola inicializacion de los codificadores.
Codificador espectral de 16,4M parametros; control de adquisicion de 0,675M.
Igualamos lectores, no la capacidad de ambos tipos de codificador.

Tabla de desarrollo (AP es una medida de discriminacion, NO porcentaje de
moleculas identificadas):
Brazo                                       AP huella AP motivos   MRR@25    Top1      Top3
{chr(10).join(rows)}

Huella: {r['fingerprint_bits_reported']} bits con soporte suficiente; motivos: {r['motifs_reported']}.
Las propiedades se predicen como recuentos log-estandarizados, no como
probabilidades calibradas de presencia. El AP usa esos scores y se conserva
el soporte positivo de cada propiedad en evaluation/per_property.json.
Que N/O o anillos tengan AP alto no implica discriminacion fina: son muy
frecuentes; siempre comparar con frecuencia y controles.

El ranking usa 3.556 consultas con al menos dos candidatas de IGUAL FORMULA
VERDADERA dentro de un catalogo de 117.324 estructuras. La respuesta esta
incluida por construccion. Pools de 2 a 232; mediana16, percentil90=78.
Hay empates de huella: Top1/Top3/MRR usan el valor esperado del desempate.
Por eso algunos conteos equivalentes no son enteros. Referencia uniforme:
MRR {r['conditional_chance_mrr25']:.6f}, Top1 {100*r['conditional_chance_top1']:.2f}%.
Techo con huella verdadera: MRR {r['conditional_oracle_mrr25']:.6f},
Top1 {100*r['conditional_oracle_top1']:.2f}%; es representabilidad, no rendimiento.
No es recuperacion abierta, score Kaggle ni comparacion con la base0.479.

Efecto del preentrenamiento frente al codificador inicial:
Delta AP de huella {c['random']['fp_macro_ap_delta']:+.6f};
delta MRR {c['random']['conditional_mrr_delta']:+.6f}, IC95 por esqueletos
[{c['random']['conditional_mrr_delta_ci95'][0]:+.6f}, {c['random']['conditional_mrr_delta_ci95'][1]:+.6f}].
Frente a adquisicion: delta MRR {c['acquisition']['conditional_mrr_delta']:+.6f}, IC95
[{c['acquisition']['conditional_mrr_delta_ci95'][0]:+.6f}, {c['acquisition']['conditional_mrr_delta_ci95'][1]:+.6f}].
Son intervalos descriptivos de desarrollo, no de confirmacion o leaderboard.
R33 baja BCE a {a['pretrained']['fp_bce']:.6f} desde {a['random']['fp_bce']:.6f}
del inicial; esa mejora media NO satisface el criterio estructural registrado.

Casos dificiles: solo56 tienen un rival de igual formula, igual esqueleto y
Tanimoto>=0,65 dentro de este catalogo reducido. R33 Top1=10/56, inicial9/56,
adquisicion9/56, prior de frecuencia10/56. MRR R33={a['pretrained']['close_in_pool']['mrr25']:.6f};
delta frente al inicial {c['random']['close_mrr_delta']:+.6f}, IC95
[{c['random']['close_mrr_delta_ci95'][0]:+.6f}, {c['random']['close_mrr_delta_ci95'][1]:+.6f}].
No prueba discriminacion mejor de isomeros cercanos. No confundir estos56 con
los258 del estrato R33 completo: aqui exigimos rival presente en el catalogo.

Control prefijado de evidencia intercambiada:342 identidades de igual formula
y firma de adquisicion comparable. MRR R33 original
{a['pretrained']['matched_permutation']['original_mrr25']:.6f} -> permutado
{a['pretrained']['matched_permutation']['swapped_mrr25']:.6f}; codificador inicial
{a['random']['matched_permutation']['original_mrr25']:.6f} ->
{a['random']['matched_permutation']['swapped_mrr25']:.6f}.
Adquisicion y prior no cambian. La evidencia espectral influye en ambos
codificadores; esa observacion no demuestra valor adicional del preentrenamiento.

Elementos poco comunes:129 identidades de desarrollo segun la definicion R32,
solo67 con rivales de formula. Top1 R33={100*a['pretrained']['rare']['top1']:.2f}% frente a
{100*a['random']['rare']['top1']:.2f}% del inicial; son pools distintos al conjunto global.
No se demuestra robustez rara. Soporte de los lectores fit/desarrollo:
B6/0, Si4/2, Se1/1, P578/110, I41/16. No sacar conclusiones para B/Si/Se.

Coste y verificacion:
- Extraccion de81.920 vistas: {extracted['seconds']:.1f}s. Cuatro lectores:
  {trained['seconds']:.1f}s total; inferencia {predicted['seconds']:.1f}s;
  evaluacion {r['seconds']:.1f}s. La mayor parte del trabajo fue preparacion/auditoria.
- GPU local RTX5070Ti; pico lector {trained['peak_allocated_gib']:.3f}GiB; CPU un hilo.
- Auditoria de36 archivos congelados/predicciones,41K alineaciones de
  adquisicion y particiones;40.960 rankings recomputados;120 AP por definicion
  de umbral;20.480 perdidas;512 consultas reproducidas con matrices CPU,
  sin importar la implementacion del lector. Error maximo de logits <6e-6.
- Checkpoints seleccionados solo en las4.096 internas; normalizacion solo fit.
  Hashes de R33 intactos; codificadores congelados, sin nuevas actualizaciones.
- Fixture tecnica inicial corregida: igualdad exacta de floats para5/6 paso
  a tolerancia1e-14, antes de cualquier entrenamiento; no cambio de metrica.
- Reservas R32/R27/R21/R22 no abiertas; sin datos/pesosNIST, nuevas fuentes,
  entrenamiento R34 completo, Kaggle, submission, GitHub ni automatizacion.

Decision operativa: ver NEXT_STEPS.txt. Conservar R33 y el inicial como dos
inicializaciones a comparar; no extender R33 por inercia ni vender su perdida
de reconstruccion como intuicion molecular generalizable.
'''
(HERE/'RESULTS.txt').write_text(report,encoding='utf-8')
next_steps='''Proximo paso tras la sonda R33 — ajuste del plan, no una corrida lanzada

R33 no pasa el criterio que exigia superar al codificador inicial y al control
de adquisicion. El siguiente trabajo util es un R34 orientado directamente a
estructura: actualizar tambien el codificador espectral, no solo sus lectores.
Mantener los datos y las reservas existentes. No dar por validado el beneficio
del preentrenamiento ni afinar parametros en este panel observado para ocultar
su resultado negativo.

Antes de una corrida larga, preparar una prueba de aprendizaje dentro de FIT:
un lote de moleculas y sus isomeros reales, dos inicializaciones (R33 y original)
y etiquetas verdaderas de huella/grupos. Verificar que ambos pueden sobreajustar
ese lote y que el objetivo separa candidatas de igual formula. Esto es una
prueba tecnica, no evidencia de generalizacion; descartar sus pesos.
Fijar arquitectura, negativos, perdidas, presupuesto y regla de seleccion antes
de mirar la nueva comparacion de desarrollo. Usar la seleccion interna ya
disponible; no abrir las1.024 reservadas ni crear una confirmacion falsa a
partir de estas4.096 ya observadas.

Para R34: huella4096 + motivos/grupos + contraste entre candidatas reales;
entrenamiento directo de los16,4M parametros. Incorporar negativos de misma
formula, declarar su cobertura y separar rivales cercanos de lejanos. El
contraste R33 usaba otras identidades, no imponia ese nivel de dificultad.
La hipotesis es que los objetivos previos no obligan a resolver conectividad;
este resultado es compatible con ella, pero no la demuestra como unica causa.
Una cabeza lineal tambien puede no leer toda la informacion de una representacion.

Comparaciones minimas: inicializacion R33 vs misma arquitectura desde cero,
mas control de adquisicion e intercambio de espectros. Comparar el mismo
presupuesto supervisado y declarar tambien las4h29m extras de preentrenamiento;
no afirmar igualdad de coste total. No multiplicar semillas hasta ver una
ventaja util, no solo descenso de BCE. No sustituir estructura por formula
verdadera en inputs del modelo que se quiera usar en test.

Tiempo provisional del siguiente trabajo:45–90min para implementar/auditar
objetivo y medir20–30min de GPU; el plan R34 principal estima3–5h GPU por
corrida, pero debe actualizarse con el benchmark del objetivo real. La sonda
de91s no mide el coste de actualizar el codificador grande. Comparar ambos
brazos completos requerira presupuesto adicional. Kaggle no se consulto en
esta sonda; antes de lanzar alli hay que confirmar cuota y tiempos propios.

El objetivo de plata sigue exigiendo recuperacion abierta y aporte sobre la
base fuerte. Esta sonda no agrega una mejora demostrada al leaderboard.
Datos externos para B/Si/Se/I siguen siendo una linea posterior con auditoria
de procedencia/exposicion, no una reparacion demostrada de este resultado.
No entrenar un especialista raro con los pocos ejemplos actuales y presentarlo
como robusto. No RL hasta tener un evaluador estructural que generalice.
'''
(HERE/'NEXT_STEPS.txt').write_text(next_steps,encoding='utf-8')
record=dict(status='COMPLETE_AUDITED_NOT_ESTABLISHED',utc=now,gate=r['gate'],
    results_sha256=sha(HERE/'RESULTS.txt'),next_steps_sha256=sha(HERE/'NEXT_STEPS.txt'),
    evaluated_sha256=sha(HERE/'evaluated.json'),audit_sha256=sha(HERE/'checks/results_audit.json'),
    reader_replay_sha256=sha(HERE/'checks/reader_cpu_replay.json'),run_freeze_sha256=sha(HERE/'RUN_FREEZE.json'),
    next_experiment_launched=False,confirmation_access=False)
save(HERE/'COMPLETE.json',record)
state('COMPLETE_AUDITED_NOT_ESTABLISHED',active_process=False,pid=None,completed_utc=now,next_experiment_launched=False)
old=read(R33/'state.json');old.update(stage='PRETRAINING_AND_STRUCTURAL_PROBE_COMPLETE',
    reviewed_utc=now,structural_probe=dict(path=HERE.relative_to(ROOT).as_posix(),status=record['status'],gate=r['gate']))
save(R33/'state.json',old)
entry=f'''\n\n{now} R33 STRUCTURAL PROBE COMPLETE_AUDITED_NOT_ESTABLISHED: four frozen encoders/readers,32768fit/4096internal/4096development,30epochs each; reader GPU91.281s,peak0.762GiB,CPU1. Conditional true-formula catalogue3556queries: pretrainedMRR.291800/Top1 13.5578%, random-encoder-trained-reader.299140/14.7741%, acquisition.284172/13.3399%; pretrained-minus-randomMRR-.007340 CI[-.012146,-.002484]. FPMacroAP.033807 vs random.034213. Close56Top1 10vs9,not established; rare67 no gain.342 matched swaps affect both spectral encoders,metadata unchanged. Audit36pins/40960rankings/120AP/20480losses/512CPUqueries PASS. Development already observed,answer-present true-formula diagnostic,NOT baseline0.479/LB/independent confirmation. R33 pretraining benefit NOT adopted; next R34 supervised backbone comparison remains to implement/benchmark,NOT launched. No active local process,Kaggle/submission/externaldata/automation;R32reserve/R27fold0/R21R22 unopened. Results and revised next steps: experiments/r33_structural_probe/RESULTS.txt and NEXT_STEPS.txt.\n'''
for name in ['experiments/STATUS.txt','CLAUDE.md']:
    path=ROOT/name;content=path.read_text(encoding='utf-8-sig').replace('all readers93.2s approximately','all readers91.281s')
    path.write_text(content+entry,encoding='utf-8')
print(json.dumps(record,indent=2))
