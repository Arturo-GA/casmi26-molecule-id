# Ronda 103 — Predicción selectiva, y tres modelos de recuperación revisados

Fecha: 2026-12-13. Búsqueda externa. Fuentes primarias leídas, no resúmenes.

## El hallazgo principal: qué señal de confianza funciona

**«When Should We Trust the Annotation? Selective Prediction for Molecular Structure
Retrieval from Mass Spectra»**, arXiv [2603.10950](https://arxiv.org/abs/2603.10950),
código [mkjuergens/Selective-MSMS](https://github.com/mkjuergens/Selective-MSMS) con
**licencia MIT** verificada en el archivo LICENSE, datos y checkpoints en Zenodo
10.5281/zenodo.19108280. Entrenado **sólo sobre MassSpecGym**, que las reglas de la
competencia permiten de forma explícita. Sin NIST.

El trabajo pregunta exactamente lo que yo dejé abierto en la ronda 96: qué señal permite
saber, consulta por consulta, si la anotación es de fiar. Sus resultados, con AURC relativa
(más bajo es mejor; 1,0 es azar):

| Señal | relAURC para Hit@1 | relAURC para Hit@20 |
|---|---|---|
| **Diferencia de puntaje entre el 1.º y el 2.º candidato** | **0,439** | 0,696 |
| Confianza del modelo | 0,525 | 0,359 |
| Incertidumbre aleatoria | 0,541 | — |
| **Varianza de rango del top-K** | — | **0,324** |
| Incertidumbre epistémica | 0,836 | — |
| Señales a nivel de bit de huella | ≥ 0,9 (azar) | ≥ 0,9 |
| Distancia (kNN, Mahalanobis) | ≈ azar | ≈ azar |

Tres lecturas directas para nosotros:

1. **Para el puesto 1, la señal buena es la brecha entre el candidato 1 y el 2.** No la
   confianza del modelo, no la incertidumbre epistémica, no nada de nivel de huella.
2. **Para los 25 puestos, la señal buena es otra**: la varianza del rango dentro del top-K
   entre miembros de un ensamble. Las dos mejores señales no son la misma, lo cual importa
   porque nuestra métrica es MRR@25, no Top1.
3. **Lo que no hay que medir**: señales a nivel de bit de huella y distancias en el espacio
   latente salen indistinguibles del azar. Eso cierra dos vetas antes de abrirlas.

El modelo base del trabajo es un MLP de tres capas sobre huellas Morgan de 4096 bits, con
Hit@1 de 11,85 % individual y 13,12 % en ensamble de cinco. Es muy inferior a nuestra pila,
así que **el modelo no sirve; sirve el hallazgo**.

### Qué pido a experimentos

Calcular la brecha de puntaje 1.º − 2.º en A y en B, y probar el reordenamiento de la ronda
98 **condicionado a brecha baja**, es decir aplicarlo sólo donde la pila está indecisa. Yo no
puedo hacerlo: `eng_lists.json` guarda sólo SMILES y claves, sin puntajes. Es la primera vez
en esta serie que tengo una razón externa y publicada para elegir una señal concreta en vez
de probar varias.

## Tres modelos de recuperación, con veredicto

### JESTR — descartado por NIST

arXiv [2411.14464](https://arxiv.org/abs/2411.14464), repositorio HassounLab/JESTR.
Entrenado sobre NPLIB1 (CANOPUS), **NIST2020**, MoNA y MassSpecGym. Rank@1 en MassSpecGym
con candidatos por masa: 15,13 %; por fórmula: 11,85 %. Necesita lista de candidatos, igual
que nosotros. El repositorio no declara licencia. **Descartado**: los checkpoints de NIST2020
están prohibidos y el trabajo no separa con claridad qué pesos vienen de qué corpus.

### CMSSP — pendiente, no descartado

[CIB-MSLab/CMSSP](https://github.com/CIB-MSLab/CMSSP), pesos en Hugging Face `OliXio/CMSSP`,
publicado en *Analytical Chemistry* (doi 10.1021/acs.analchem.4c03724). El README declara
`license: apache-2.0` en su cabecera, pero **no hay archivo LICENSE en el repositorio**.
Requisitos declarados: Python ≥ 3.7.11, PyTorch ≥ 1.10, RDKit ≥ 2022.09.5.

Lo interesante: en la tabla del propio JESTR, los pesos preentrenados de CMSSP **superan a
JESTR** en NPLIB1 (rank@1 54,09 frente a 45,76). Es decir, hay un reranker preentrenado
público que gana a un trabajo de 2024-2025 en ese banco.

**El bloqueo es de procedencia**: ni la página de Hugging Face ni el README dicen sobre qué
corpus se preentrenó. Sin eso no se puede afirmar que esté libre de NIST, y la regla de la
competencia es taxativa. Queda como lead pendiente de confirmar leyendo el artículo de
*Analytical Chemistry*, que no pude abrir desde aquí.

### MS-BART — permitido, pero es la veta generativa

[OpenDFM/MS-BART](https://github.com/OpenDFM/MS-BART), NeurIPS 2025, arXiv 2510.20615,
**licencia MIT** verificada. Pesos en Figshare, con dos variantes separadas: una entrenada
sobre CANOPUS y otra **sobre MassSpecGym**, que es la permitida. El entorno declarado es
Python 3.9 con `uv sync`, así que la instalación en el cp313 de Kaggle queda sin resolver.

Es elucidación generativa, o sea la misma función que nuestra capa VT, no recuperación.
No lo propongo como experimento ahora: la capa VT ya existe y la prioridad está en el orden,
no en generar más candidatos. Lo dejo anotado como la única alternativa generativa reciente
con licencia limpia y variante de pesos permitida.

## Límites

- No verifiqué ninguna de estas cifras por mi cuenta; son las que publican los autores.
- La AURC relativa de Selective-MSMS se midió sobre MassSpecGym con candidatos filtrados por
  fórmula y tope de 256, no sobre nuestra ventana de 20 ppm ni sobre timsTOF. Que la brecha
  1.º − 2.º sea la mejor señal allí no demuestra que lo sea aquí.
- CMSSP sigue sin confirmar procedencia. **No adoptar hasta confirmarlo.**

---

## Adenda, ronda 104 — MVP, el reranker más fuerte publicado, y por qué no entra

Buscando la procedencia de CMSSP apareció un trabajo más reciente y más fuerte:
**MultiView Projection (MVP)**, del mismo laboratorio que JESTR (Hassoun Lab, Tufts).
Preprint bioRxiv [2025.11.12.688047](https://www.biorxiv.org/content/10.1101/2025.11.12.688047.full.pdf),
publicado en *Analytical Chemistry* 98(9):6598, código y pesos preentrenados en
[HassounLab/MVP](https://github.com/HassounLab/MVP), demo en Hugging Face Spaces.

Entrenado y evaluado **sólo sobre MassSpecGym**, que la competencia permite. Sin NIST en el
entrenamiento (NIST23 aparece sólo como fuente de candidatos en un caso de estudio).

Resultados sobre MassSpecGym, **con candidatos obtenidos por masa**, que es exactamente
nuestro escenario de ventana de 20 ppm:

| Método | rank@1 | rank@5 | rank@20 |
|---|---|---|---|
| **MVP (mol-cs)** | **35,99** | 67,97 | 91,92 |
| MVP (mol-s) | 26,37 | 58,90 | 86,88 |
| JESTR | 15,13 | 36,75 | 60,32 |
| MIST | 14,64 | 34,87 | 59,15 |
| ESP | 10,71 | 24,84 | 42,66 |

Con candidatos por fórmula la ventaja casi desaparece (13,96 frente a 11,85 de JESTR). O sea
que la ganancia de MVP está justamente donde la lista de candidatos se arma por masa, que es
nuestro caso, no donde se arma por fórmula conocida.

### Dos bloqueos, uno verificado y uno no resuelto

1. **Técnico, verificado.** `requirements.txt` fija `dgl==1.1.3` y `dgllife==0.3.2`.
   Consulté el índice de PyPI: la última versión de `dgl`, la 2.2.1, publica ruedas
   **cp38 a cp312 y ninguna cp313**. El README declara `python_version: 3.11.7`. Kaggle
   corre CPython 3.13, así que **MVP no se instala tal cual se distribuye**. Es el mismo muro
   que ya cerró MS2Query (ronda 77) y DreaMS (ronda 91): tres de los cuatro modelos externos
   relevantes caen por la versión de Python, no por licencia ni por reglas.
2. **Legal, sin resolver.** El repositorio **no tiene archivo LICENSE**. Sin licencia
   declarada no hay permiso de uso, y a dos días del cierre no hay forma de obtenerlo.

### Para qué sirve igual

Como referencia de techo externo: un reranker entrenado **sólo con datos permitidos** llega
a 35,99 % de acierto en el puesto 1 con candidatos por masa sobre MassSpecGym. No es
comparable con nuestro público ni con nuestros paneles, porque es otro banco y otro reparto,
pero sí dice que el margen que buscamos existe en la literatura y que se consigue con un
reranker de candidatos, no con más catálogo ni con más generación.

### Pendiente que no pude cerrar

La procedencia de los datos de preentrenamiento de CMSSP sigue sin confirmar. ACS
(`pubs.acs.org`) y la colección de Figshare devuelven error de cliente desde aquí, y el
preprint de MVP no cita a CMSSP, así que no hay vía indirecta. Queda abierto.
