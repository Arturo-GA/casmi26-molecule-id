"""Record the reviewed result without modifying frozen scientific artifacts."""
from pathlib import Path
import json
import hashlib
from datetime import datetime, timezone

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p,value):
    Path(p).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')

assert not (HERE/'COMPLETED_REVIEW.json').exists(),'Already finalized'
review=read(HERE/'checks/review.json')
assert review['status']=='PASS'
assert review['review_code_sha256']==sha(HERE/'review_completed.py')
result=read(HERE/'RESULTS.json'); state=read(HERE/'state.json')
assert sha(HERE/'RESULTS.json')==state['results_sha256']
assert result['selection']['winner']=='mass_distance'
assert result['internal_B']['gate_pass'] and result['development']['gate_pass']
now=datetime.now(timezone.utc).isoformat()
status='COMPLETE_AUDITED_POSITIVE_MASS_CONTROL'
dev=result['development'];baseline=dev['arms']['baseline'];winner=dev['arms']['mass_distance']

card={
    'status':'SELECTED_COMPONENT_FOR_OBSERVED_DEVELOPMENT_ONLY',
    'utc':now,
    'name':'R34 pretrained fingerprint score plus precursor mass compatibility',
    'source_experiment':'R36',
    'weight':16.0,
    'weight_selected_on':'internal_A_2095',
    'weight_at_upper_grid_boundary':True,
    'precursor_tolerance_ppm':20,
    'candidate_catalogue':'R35 public train plus COCONUT; unchanged',
    'two_views':'same R34 pairs as R35',
    'representation_score':'fp_score - 16 * max(1,IQR(identity_fp_scores)) * (minimum_abs_precursor_ppm/20)**2',
    'identity_score':'maximum COMBINED representation score for the metric identity',
    'tie_break':'descending score, then ascending canonical identity index',
    'composition_head_enabled':False,
    'query_gold_formula_input':False,
    'calibrated_probability_available':False,
    'public_0479_increment_measured':False,
    'new_network_training':False,
    'sources':{
        'freeze_sha256':sha(HERE/'RUN_FREEZE.json'),
        'selection_sha256':sha(HERE/'selection/selection.json'),
        'results_sha256':sha(HERE/'RESULTS.json'),
        'audit_sha256':sha(HERE/'checks/review.json'),
        'development_predictions_sha256':sha(HERE/'predictions/development/mass_distance.npz'),
    },
}
save(HERE/'ADOPTED_COMPONENT.json',card)

lines=[
    'R36 — resultado revisado: mejora importante de nuestra recuperacion con masa',
    'Revisado '+now,
    status,'',
    'Decision: conservar como componente candidato R34 preentrenado + compatibilidad',
    'con la masa del precursor, peso16 seleccionado solo en interno A. La mejora',
    'principal corresponde a ese control fisico sencillo, no a las cabezas nuevas',
    'de conteos. No es una comparacion con la base publica0.479/0.480 ni score Kaggle.',
    '',
    'Se reutilizaron predicciones GPU de R34 y el catalogo R35. Sin nuevo entrenamiento.',
    'Corrida cientifica: 04-nov04:18:06 a04:22:34UTC; 03-nov23:18 a23:22Peru.',
    'Duracion4min28s. CPU1, sin GPU ni internet; auditoria aritmetica16s.',
    'Preparacion, implementacion y revision requirieron tiempo adicional.',
    '',
    'MISMO PANEL DE DESARROLLO OBSERVADO:4096CONSULTAS',
    'Mismo catalogo725059representaciones/707716identidades, ventana20ppm, dos vistas.',
    'MRR@25 promedia el inverso del rango correcto, con0 fuera de25.',
    'Top1/Top3/Recall25 son probabilidades esperadas bajo empates a tolerancia1e-6.',
    'El conteo operativo con desempate determinista se reporta por separado.',
    '',
    'Variante                         MRR25    Top1       Top3       Recall25',
]
for arm,label in [('baseline','R35 red'),('spectral_counts','Red + conteos previstos'),('mass_distance','Red + compatibilidad de masa')]:
    m=dev['arms'][arm]['metrics']
    lines.append(f"{label:32s} {m['mrr25']:.6f} {m['top1']:10.4%} {m['top3']:10.4%} {m['recall25']:10.4%}")
lines += [
    '',
    'Red+masa menos R35: deltaMRR+.139886, IC95scaffold[+.132422,+.147372];',
    'Top1+12.5671puntos porcentuales, IC95[+11.5261,+13.6004];',
    'Recall25+8.1814puntos, IC95[+7.2852,+9.0439].',
    'Top1 operativo:780/4096 ->1293/4096. No interpretar los empates como aciertos enteros.',
    '',
    'SELECCION Y CONTROLES',
    'Antes de puntuar, interno4096 dividido por hash de esqueleto: A2095/B2001.',
    'A eligio pesos de conteos espectrales.125, adquisicion0, scratch0, masa16.',
    'El ganador global fue masa16; no se cambio despues de ver B o desarrollo.',
    'La rejilla terminaba en16: es el mejor peso probado, no un optimo demostrado.',
    'B: MRR.333875 ->.470109; delta+.136234, IC95[+.124547,+.148028].',
    'Paso los limites de dano de Recall25 y MRRraros. B no es confirmacion nueva:',
    'R34 ya uso ese interno para checkpoints y R33 para preentrenamiento.',
    '',
    'Los conteos dan deltaMRR+.003063, IC95[+.001890,+.004288], en desarrollo.',
    'Contra conteos permutados dentro de masa2Da/aducto/instrumento:',
    'B,1643consultas cambiadas: delta+.000160, IC95[-.001076,+.001286];',
    'desarrollo,3448cambiadas: delta+.001983, IC95[+.000787,+.003213].',
    'Evidencia pequena e inconsistente entre paneles sobre la informacion propia',
    'del espectro. El brazo de conteos no supera al control de masa y no cumple',
    'el criterio preinscrito para adoptar la composicion como señal principal.',
    'No se probo combinar masa+conteos; no atribuir al conteo la ganancia de masa.',
    'B/Si/Se se excluyeron antes por15/15/2positivos en fit; siguen sin soporte.',
    '',
    'ESTRATOS DESCRIPTIVOS, SIN ELEGIR PESOS CON ELLOS',
    'Raros129: MRR.566762 ->.634592; Top1esperado41.09% ->49.42%.',
    'Cercanos258: MRR.276331 ->.362426; Top1esperado10.85% ->15.89%.',
    'Pertenencia aCOCONUT222: MRR.236261 ->.316411.',
    'Pertenencia aEnveda3289: MRR.332975 ->.476877.',
    'No son estratos exclusivos, ni demuestran precision sobre quimica nunca vista.',
    'No se calcularon IC de esas diferencias; se usan como diagnostico.',
    '',
    'QUE EXPLICA LA GANANCIA Y QUE SIGUE PENDIENTE',
    'La red puntua las huellas estructurales; masa16 reduce el score de candidatas',
    'cuyo precursor encaja peor con lo observado. No se entrega la formula correcta.',
    'Masa y conteos no separan isomeros de igual formula/composicion isotopica.',
    'La mejoria del estrato cercano puede venir de quitar rivales de otra formula;',
    'no prueba resolver la posicion de los enlaces dentro de un grupo de isomeros.',
    'La masa sola en R35 dabaMRR.152602; el resultado actual usa red+masa.',
    '',
    'LIMITES DE VALIDACION',
    'Desarrollo ya se ha observado en etapas anteriores; no es reserva nueva.',
    'Las4096respuestas estan en el catalogo publico por su procedencia en train.',
    '4095estan en ventana20ppm. R32 preselecciono calidad de masa usando error',
    'derivado de formula, con un nulo no filtrado: esto favorece una masa fiable.',
    'La cobertura y la magnitud de la ganancia pueden no repetirse en test.',
    'MRR.476910 aqui NO es comparable al LBpublico0.479, aunque se parezcan.',
    'Falta una prueba incremental contra la base comunitaria con los mismos casos',
    'y candidatos. No demuestra generalizacion de clase3 ni nivel de medalla.',
    'No usar las confianzas calibradas deR35 como probabilidades deR36.',
    '',
    'AUDITORIA',
    'Segundo codigo propio; no es revision externa. PASS:72hashes,112002rankings',
    'recalculados,38intervalos bootstrap por scaffold5000/seed36036,512vectores',
    'de atomos contados otra vez;96consultas con barrido completo de ventana y',
    '1120representaciones con replay escalar de logits/Huber/masa.',
    'Error de logit0, error maximo de penalizacion2.22e-16. Lambda0 reproduceR35.',
    'Pesos escogidos en A reproducidos; predicciones congeladas antes de unir',
    'etiquetas de B/desarrollo. Fuentes, scripts y resultados cientificos intactos.',
    'Todas las permutaciones y la separacion por esqueleto reproducidas.',
    '',
    'No se abrieron reservas R32/R27fold0/R21/R22. R36 no lanzo Kaggle, submission',
    'ni automatizacion. Trabajo publico de otros chats separado; no modificarlo.',
    'Siguiente experimento no lanzado durante este cierre. VerNEXT_STEPS.txt.',
]
(HERE/'REVIEWED_RESULTS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8')

next_steps='''Siguiente paso recomendado despues deR36 — pendiente, sin lanzamiento

Objetivo: medir valor incremental de nuestro encoder sobre la base comunitaria
fuerte, porque una mejora sobre nuestra recuperacion sola no garantiza sumar al LB.
R36 queda como componente comparador red+masa16; sus pesos permanecen congelados.

1. Reconciliar el trabajo del otro chat en public_base_test_context y la base
   publica0.480. Leer estados/recibos antes de descargar, ejecutar o enviar;
   no duplicar notebooks o submissions ni asumir que terminaron.

2. Preparar una comparacion pareada en un panel permitido, previo a los envios:
   exactamente las mismas consultas, union de candidatas y exposicion declarada
   para base comunitaria y nuestro componente. La auditoria de profundidad del
   pool indica contexto mediano76candidatas, frente a25finales: usar el contexto
   anterior al corte para no descartar la respuesta por construccion del ensayo.
   Incluir base sola, base+FP_R34 y base+FP_R34+masa16; el control de masa sola
   sobre la base debe identificar mejoras explicables por precision de masa.
   Pesos de fusion en calibracion, todos congelados antes de la evaluacion final.
   Estimar duracion con smoke de12consultas antes de comprometer GPU; objetivo
   inicial de preparacion1-3h, ejecucion segun caches y tamano del panel.

3. Reportar MRR/Recall25 incondicional y casos de misma formula por separado.
   Mantener las ausencias en el denominador. Comparar dentro del mismo conjunto
   de candidatos para separar recuperacion, eliminacion de otras formulas y
   orden de isomeros. Incluir intercambio de espectros dentro de igual formula
   como control del score estructural (no como control de conteos).

4. Si la red aporta dentro de formulas sobre la base fuerte, justificar entonces
   un entrenamiento mas especializado: negativos dificiles de igual formula,
   coherencia entre energias y contrastes entre isomeros cercanos. Priorizar una
   sola hipotesis y controles por entrenamiento para atribuir la ganancia.
   Las cabezas B/Si/Se requieren mas ejemplos licitos auditados; R36 no aporta
   evidencia para escalar esas cabezas. No introducir NIST ni etiquetas del test.

5. Conservar las reservas hasta definir pipeline/criterios finales. Un resultado
   nulo sobre la base fuerte debe detener una familia de ajustes que solo repita
   señal ya disponible; volver a cobertura y estructura, sin buscar por el LB.

No extender lambda por encima16 usando desarrollo, no recalibrar probabilidades
en el mismo panel y no presentar este MRRlocal.47691 como scorepublico.479.
La combinacion masa+conteos no se ha probado: debe declararse experimento nuevo
si se decide estudiarla; prioridad menor que demostrar aporte sobre la base fuerte.
'''
(HERE/'NEXT_STEPS.txt').write_text(next_steps,encoding='utf8')

receipt=read(HERE/'launch_receipt.json')
receipt.update(status=status,active_process=False,completed_utc=state['completed_utc'],reviewed_utc=now)
save(HERE/'launch_receipt.json',receipt)
state.update(stage=status,active_process=False,updated_utc=now,reviewed_utc=now,
             audit_sha256=sha(HERE/'checks/review.json'),adopted_component='mass_distance_16',
             adoption_scope='observed_development_only',new_network_training=False,
             kaggle_action_by_R36=False)
save(HERE/'state.json',state)
completion={'status':status,'utc':now,'active_process':False,'next_experiment_launched':False,
            'kaggle_action_by_R36':False,'other_chats_not_modified':True,
            'results_sha256':sha(HERE/'RESULTS.json'),'audit_sha256':sha(HERE/'checks/review.json'),
            'reviewed_results_sha256':sha(HERE/'REVIEWED_RESULTS.txt'),
            'adopted_component_sha256':sha(HERE/'ADOPTED_COMPONENT.json'),
            'next_steps_sha256':sha(HERE/'NEXT_STEPS.txt'),
            'reviewer':'own independent arithmetic replay; not external review'}
save(HERE/'COMPLETED_REVIEW.json',completion)
note=('\n\n'+now+' R36 COMPLETE_AUDITED_POSITIVE_MASS_CONTROL: scientificcompute4m28s,CPU1,offline,nonewtraining/GPU. '
      'InternalA2095 selected mass_distance16 (uppergridboundary),spectralcounts.125,acquisition0,scratch0; B2001 passed beforedevelopment. '
      'Observeddevelopment4096 sameR35catalog/20ppm: red+masaMRR.476910/Top1 31.5086%/Top3 56.8486%/Recall25 92.2279%; '
      'R35.337024/18.9414%/39.3742%/84.0465%. DeltaMRR+.139886CI[+.132422,+.147372]; operationalTop1 780->1293. '
      'Compositiononlydelta+.003063; vspermutation B+.000160CIcrosses0,dev+.001983CIpositive,notconsistent; farbelowmasscontrol. '
      'No goldformula input; isomer discrimination NOT established bymass. Own independentaudit72hashes/112002rankings/38CIs/512atomcounts/96queryrawreplaysPASS. '
      'Knowncatalog answers and massqualitypreselection limitgeneralization; observeddevelopment,NOTpublic0.479orKagglescore. '
      'No R36Kaggle/submission/automation; otherchat0.479/0.480workuntouched. Reservesunopened. '
      'ADOPTED_COMPONENT/REVIEWED_RESULTS/NEXT_STEPS/COMPLETED_REVIEW saved. Recommend fixed-candidate incrementaltestagainststrongpublicbase beforemoretraining; R37notlaunched.\n')
for path in (ROOT/'experiments/STATUS.txt',ROOT/'CLAUDE.md'):
    with path.open('a',encoding='utf8') as handle:
        handle.write(note)
print(json.dumps(completion,indent=2))
