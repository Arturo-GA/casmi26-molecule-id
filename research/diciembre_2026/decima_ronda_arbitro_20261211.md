# CASMI 2026, décima ronda: árbitro de cabeza entre la base y el prior (11-dic-2026, ~14:10 UTC)

## De dónde salieron las dos últimas ideas (respuesta a Arturo)

- **Quitar STRAT (y después VT).** No sale de ningún artículo. Medí cada etapa del 0,531 por separado con los snapshots `submission_pre_*.csv` que dejaron nuestros replays de Rypar, CIeaD y Myco ([octava ronda](octava_ronda_poda_linaje_20261211.md)). La intuición de fondo es que las etapas añadidas al final del linaje público se ajustaron contra 124 moléculas del tablero público, con ganancias menores que un acierto. Lo más probable era que algunas fueran ruido o sobreajuste, y la medición lo confirmó en dos.
- **Prior desglosado (proveedores, bibliotecas, literatura).** Sale de juntar tres cosas:
  1. Nuestro dato: cuando la respuesta no sale primera, en 138 de 139 casos es un isómero de la misma fórmula y poco parecido a la elegida.
  2. El H-3 de experimentos: la popularidad sola explica 189 de 223 aciertos en las 250 de Enveda.
  3. Las columnas separadas que trae la tabla de popularidad ya montada (`n_vendors`, `src_spectral_library`, `log1p_mesh`…; se ven en `baseline/kaggle_v1/source_decoded/frozen_0465/cell_12.py`).
  - La hipótesis de que proveedores y bibliotecas pesan más viene de la norma de identificación de metabolitos (Metabolomics Standards Initiative, Sumner et al., *Metabolomics* 2007). El nivel 1 exige comparar con un estándar auténtico, así que una molécula que Enveda pudo confirmar casi seguro tiene estándar comprable o ya medido.

## Dato nuevo para esta ronda (de los JSON de H-3 de experimentos)

| Panel | Aciertos de la base | Aciertos del prior solo | Ambos | Solo el prior acierta | Solo la base acierta |
|---|---:|---:|---:|---:|---:|
| NP-250 | 223 | 202 | 189 | **13** | 34 |
| CIeaD | 65 | 51 | 32 | **19** | 33 |
| Rypar | 8 | 4 | 3 | **1** | 5 |
| Myco | 11 | 5 | 2 | **3** | 9 |

Hay **36 primeros puestos que el prior acierta y la base no**, frente a 81 al revés. Si se pudiera saber de antemano en qué casos creerle al prior, se recuperaría parte de esos 36 sin tocar los 81.

## P-9. Árbitro de cabeza: base o prior (CPU, 3–4 h)

**Dónde actúa:** solo en las listas donde el primero de la base y el primero del prior difieren. Se excluyen las que tienen biblioteca ≥ 0,8.

**Rasgos por lista:**
- margen de la base entre el 1.º y el 2.º, si se guarda el score final, o el puesto que la base da al candidato del prior;
- z del prior para los dos candidatos y su diferencia;
- logits FRNet de los dos (ya calculados en exp53/exp101);
- similitud de biblioteca máxima;
- número de candidatas de la misma fórmula;
- si la molécula tiene espectros en las dos polaridades.

**Modelo:** regresión logística (pocos parámetros) que predice "acierta el prior".
- Se cambia el líder solo si la probabilidad es ≥ τ.
- τ se fija en el panel de ajuste para tener ≥ 2 aciertos por cada error.

**Validación:** ajustar en las 294 y evaluar en NP-250 + 63; después al revés. Control: rasgos barajados.

**Criterio:** en el panel de evaluación, ≥ +3 primeros netos en las dos direcciones, 0 pérdidas en listas protegidas y ΔMRR con IC > 0.

**Objeción más fuerte:**
- Son pocos casos de desacuerdo para ajustar: unos 150 entre todos los paneles.
- El prior también entra ya dentro de la base, así que parte de los 36 puede ser ruido irrecuperable.
- Si P-7 (prior desglosado) mejora el prior, conviene correr P-9 con el prior nuevo.
