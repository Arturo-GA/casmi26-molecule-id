# Experimentos CASMI en CPU

Puedes apagar la PC. Los cálculos locales de esta tanda terminaron o se trasladaron a Kaggle. Exp80 continúa en la CPU de Kaggle. [Ejecución privada](https://www.kaggle.com/code/jarturo/casmi26-exp80-atlas-cpu)

| Experimento | Qué mide | Registro |
|---|---|---|
| Exp80, ICEBERG + GLACIER | En 203 productos naturales reservados respecto de los cuatro lotes de atlas anteriores, mide cuántas omisiones de Exp64 entran en el top 25, qué aciertos desplazan y cuántos candidatos en puestos 2–5 ascienden correctamente al primero. De los 203, 201 tienen ventana elegible, repartidos en 197 combinaciones de fórmula y aducto. Incluye un control con picos donantes. | [Estado del proceso](atlas.json) · [Avance de ventanas](../exp80/progress.json) · [Protocolo](../exp80/PROTOCOL.md) |
| Exp79, tres redes RRC2 | Evalúa cabeza y cola sobre 294 productos naturales y 40 daphnanos. También examina dos tamaños de repertorio para un estándar independiente. Terminó en menos de tres minutos. | [Resultados](../exp79/RESULTADOS.md) · [Estado final](rrc2.json) |
| Exp78, FraGNNet | Terminó con 29 consultas y 253 pares consulta–candidata. Ninguna de las ocho identidades omitidas figuraba entre las candidatas del piloto. Hubo cero rescates y cero pérdidas. | [Resultados](../exp78/RESULTADOS.md) · [Estado final](fragnnet.json) |
| Exp81, combinación de FRNet y RRC2 | Terminó en 288 consultas con ambos rankings comparables. El intercambio de una pareja entre los puestos 2 y 5 sumó +0,00226 de MRR sobre Exp74, con un intervalo del 95 % de −0,00069 a +0,00550. | [Informe](../exp81/README.md) · [Resultados](../exp81/results.json) |
| Exp82, FraGNNet con más candidatas | Amplía el universo a las candidatas omitidas que quedaron entre las 25 primeras de ICEBERG, incorpora el puesto 25 de la base como comparador y conserva las restricciones espectrales del piloto. Hay 248 consultas puntuables de las 294 originales y 3.709 pares consulta–candidata, evaluados con picos reales y donantes. | [Estado](fragnnet_amplio.json) · [Registro de inferencia](../exp82/run.log) · [Protocolo](../exp82/PROTOCOL.md) |

Exp80 dispone de 330 minutos de cálculo en Kaggle, con un límite externo de seis horas. La copia verificada contiene 73 ventanas completas y el resultado de ICEBERG para la siguiente. El registro en vivo confirmó que GLACIER calculó esa ventana en Kaggle. Los informes finales se guardan en los archivos de salida del notebook. [Registro del arranque remoto](../exp80/kaggle_cpu/remote_start.log)

FraGNNet se reinició a las 16:13 de Lima tras corregir el sufijo de los archivos temporales de fragmentación. Se archivaron los recibos de la ejecución defectuosa. El control con caché vacía generó 16 archivos válidos y 32 puntuaciones finitas. La corrida corregida tiene un límite externo de 55 minutos y guarda su evaluación en `exp78/results.json` al completar el panel. [Auditoría y control de FraGNNet](../exp78/RESULTADOS.md)

Durante la prueba del supervisor se verificaron la salida normal, el vencimiento del plazo, la terminación del proceso hijo y de su descendiente y la liberación de la solicitud de energía. El supervisor no relanza automáticamente ningún cálculo. [Recibo de la prueba de cierre](autocierre_prueba.json) · [Supervisor](supervisor.py)

Exp82 terminó a las 16:39 de Lima con las 248 consultas programadas. Puntuó 3.706 de 3.709 pares consulta–candidata. Entre las 68 identidades omitidas por Exp64, 13 llegaron a la comparación. El espectro real recuperó Kakuol en el puesto 25 y desplazó a Aspidin BB, con cambio neto de MRR igual a cero. El donante recuperó cero y desplazó dos aciertos. [Resultados de FraGNNet](../exp82/RESUMEN.md)

La copia de Windows siguió avanzando durante la subida y llegó a 84 ventanas antes de detenerse. Sus recibos se conservaron. El aviso local de Windows también se cerró. [Cierre de la copia local](atlas.json) · [Cierre del aviso](aviso.json)

En Kaggle, el control 59547690 obtuvo 0,531. El reintento 59557213 de Exp19 seguía pendiente en la consulta de las 16:41. El notebook previo de MIST ya terminó y el FRNet privado en cola fue cancelado. La migración de Exp80 es un cálculo de investigación en CPU. Los envíos oficiales se registran aparte. [Control oficial](../baseline/team_control_0531/official_59547690.json) · [Exp19](../exp19/competition_candidate/official_59557213.json) · [MIST](../exp17/competition_candidate/readback_v1/exp17_consensus_receipt.json) · [Cancelación de FRNet](../exp53/competition_candidate/COLA_PRIVADA.md)
