# EXP86: hermanas del test como padres de análogos

Código en `KAGGLE/CASMI/exp86/`; copia en [exp86/](exp86/). Etiquetas solo para evaluar.

## Construcción (sin etiquetas)

- **Hermanas:** dentro del mismo panel, consultas con el mismo aducto, coseno modificado ≥0,6 y Δm de precursor explicable (±0,005 Da) por una sola modificación: +O, +CH2, +H2O, +hexosa, +pentosa, +desoxihexosa, +glucurónido, +malonilo, +acetilo, +prenilo, +metoxilo, +2H, o la inversa de cualquiera.
- **Volumen:** 454 enlaces. 105 de 294 consultas tienen hermana: 38/43 en Rypar, 61/200 en CIeaD y 6/51 en Myco.
- **Hijos:** se generan con reacciones RDKit sobre las candidatas .531 de la hermana.

## Resultados

| Variante | Omisiones cubiertas (de 37 con hermana) | Pool mediano | Control con hermana al azar |
| --- | ---: | ---: | ---: |
| Oráculo: estructura verdadera de la hermana | 15/21 en Rypar, 16/72 en total | — | 0 |
| Primer puesto .531 de la hermana | 1 | 7 | 0 |
| Top-3 de la hermana | 5 | 22 | 0 |
| Top-5 de la hermana | 7 | 36 | 0 |
| Top-10 de la hermana | 8 | 75 | 1 |
| Top-25 de la hermana | 11 | 187 | 2 |

**Ordenación del pool (K=5):**
- Por soporte (número de hermanas que generan el mismo hijo), la respuesta queda en el top-3 en 3 de los 7 casos cubiertos.
- FRNet no ayuda a ordenar:
  - Da −inf en 3 de los 7 casos.
  - El mejor hijo según soporte y FRNet solo es correcto en 1 de 7.
- **Política de cola** (top-3 por soporte en las posiciones 23–25):
  - Real: 3 rescates. Control: 1.
  - 2 consultas tienen la verdad en 23–25 y la perderían.
  - Ganancia neta de unos +0,0003 en MRR.
- **Política de posición 2** (FRNet por encima de todo el top-9 y soporte ≥2): 4 disparos, 0 aciertos.

**Promoción coherente por pares (variante ii):**
- Real: +2 primeros puestos netos en 294 (Rypar +3/−1, CIeaD 0/0 con margen 1,0). Control: 0 ganancias.
- La precisión es baja: solo 2–3 aciertos por cada 16–18 cambios.

**Unicidad de fórmula:** solo hay 1 colisión de primer puesto en 294 (Rypar), y no era correcta.

## Decisión

No se empaqueta: no cumple el criterio de ≥2 rescates por encima del control con 0 pérdidas en la cola. Hay techo (16 omisiones con padre correcto), pero falta un puntuador que ordene los hijos. FRNet no sirve para esto.

**Siguiente paso posible:** puntuar el pool con ICEBERG (simulación de fragmentos) en GPU, en la RTX local o en RunPod. Solo vale la pena si los hijos pudieran ir a la cabeza: en la cola, el techo máximo es +0,0005.

## Ampliación del 9-dic, tarde: puntuador de sitio e ICEBERG local

| Ordenador del pool (K=5) | Verdad 1.ª del pool | Mejor política de inserción | Control |
| --- | ---: | --- | --- |
| Soporte | 1/7 | — | — |
| Sitio (ModiFinder/Ascore, `site_score.py`) | **3/7** (mediana 4) | posición 5: +0,0013 MRR/294; posición 2: −0,005 | 0 aciertos; puntaje >2 en 6 frente a 59 reales |
| ICEBERG público en la RTX (`ice_pool.py`) | 1/4 cubiertos | cabeza: 18 disparos, 0 aciertos; cola: 1 rescate | 0 |

**Decisión:** EXP86 queda cerrado para el envío.
- El puntuador de sitio reconoce las relaciones de hermanas reales, pero acierta el hijo exacto demasiado pocas veces.
- ICEBERG no ordena mejor.

**Aductos negativos:** las masas de formiato y Cl son correctas en `eng/pv.py`. Solo 2 de 400 moléculas del test visible dependen únicamente de esos aductos, así que no hay corrección gratis.
