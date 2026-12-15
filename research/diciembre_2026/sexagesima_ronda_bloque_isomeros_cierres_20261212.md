# Ronda 60 — El bloque de isómeros: dos candidatos más, los dos cerrados

Fecha: 2026-12-12. **Dato** = verificado con fuente; **inferencia** = mía.

El bloque sin método sigue siendo el rango 2: **54 de las 357 listas limpias, +0.0756** si se
pudiera voltear. Busqué métodos publicados que ataquen específicamente candidatos de la
**misma fórmula**. Encontré dos y los dos quedan fuera.

## 1. SF-Matching (EMBL, *Bioinformatics* 2019) — cerrado por licencia y por entorno

**Dato (procedencia, a favor).** Según el preprint, los modelos se entrenaron con **34 672
espectros de GNPS, MassBank y bases internas, 5 994 moléculas únicas**. No menciona NIST. Es
decir, la procedencia **no** es el problema.

**Dato (lo que lo cierra).**
1. La página de descarga **no declara licencia** alguna. Sin licencia no se empaqueta en un
   dataset de Kaggle ni se usa en una entrega.
2. Las dependencias son de la era Python 3.6: `rdkit 2017.09.2`, `scikit-learn 0.20.3`,
   `pandas 0.24.2`, `numpy 1.16.2`, `Cython 0.29.6`. Los modelos preentrenados son *pickles*
   de scikit-learn 0.20; **no se cargan** en el 1.x que trae Kaggle con cp313.
3. Tamaño: el paquete con modelos prefabricados pesa **~106 GB** (con biblioteca
   precalculada, ~19 GB). Fuera de cualquier presupuesto de dataset.

**Dato (su rendimiento, en su propio texto).** En CASMI 2017 todos los métodos caen por debajo
del 60 %, y SF-Matching queda algo peor que CFM-ID en tres bases y muy peor en ChEMBL. Su
mejor resultado es el **consenso con CSI:FingerID**: por encima del 90 % en CASMI 2016 y
EMBL-MCF, unos 20 puntos sobre cualquier método individual, **pero cubriendo solo ~55 % de los
espectros**. Nota: su evaluación usa candidatos de una base, no restringidos a la misma
fórmula, y descarta los espectros cuya molécula verdadera falta en la base — el mismo sesgo
que ya criticamos en el R35 nuestro.

**Inferencia.** La parte interesante no es el programa sino el patrón: la ganancia aparece en
el **consenso con abstención**, no en el reordenador. Pero eso es justo lo que C54 cerró con
datos nuestros: en las 19 cabezas donde A y B difieren, A gana 0 y B gana 8, así que una
compuerta protectora protege cabezas que B no está rompiendo.

## 2. MS2MetGAN (arXiv 2603.13342) — cerrado por falta de artefactos

**Dato.** Autocodifica estructuras y espectros a vectores latentes y entrena un GAN cuyo
discriminador ordena candidatos. Entrenado con **MoNA** (51 934 espectros `[M+H]+`,
consolidados a 10 566); **no menciona NIST**. Sus negativos iniciales son isómeros
estructurales de PubChem con **misma fórmula y similitud MACCS ≤ 0.75**, y el conjunto de
prueba con señuelos isoméricos usa hasta diez isómeros por compuesto verdadero.

**Dato (cifras).** Top-1 medio **79.35 %** con señuelos isoméricos, frente a 68.72 % de
SF-Matching; y 76.33 % contra MetaCyc, frente a 69.21 % de MIDAS. **Pero** en CASMI 2022 cae a
**37.89 %**, donde CSI:FingerID llega a 77.64 %, y los propios autores lo atribuyen a patrones
de fragmentación ausentes de su entrenamiento.

**Lo que lo cierra.** No publica código ni pesos: solo un servidor web y los vectores latentes
precalculados de **MetaCyc v29.0**. Para nosotros eso es inservible por dos razones: necesita
codificar candidatos nuevos (los nuestros no están en MetaCyc) y la competencia es *code
competition* sin internet.

**Inferencia aprovechable, no adoptable hoy.** Su receta de entrenamiento —negativos duros de
**misma fórmula** con MACCS ≤ 0.75— es la variante que nuestro R34 no usó (R34 usó pérdida de
candidatos con fórmula verdadera, sin filtro de similitud). Queda escrito como diseño para
después del cierre, no como experimento para estos dos días.

## 3. Conclusión de la serie 54-60 sobre el bloque de rango 2

Cuatro intentos documentados, cuatro negativos, cada uno por una razón distinta:

| Vía | Por qué no |
|---|---|
| Reordenador propio sobre rangos 1-2 | medido: precisión < 0.5; intercambios de margen bajo −0.013 a −0.017 |
| Confianza estilo COSMIC como compuerta (C54) | sus pesos están entrenados con NIST 2017; y A no gana ninguna cabeza donde difiere de B |
| SF-Matching | sin licencia, pickles de sklearn 0.20, 106 GB |
| MS2MetGAN | sin código ni pesos; latentes solo de MetaCyc |

**Inferencia, dicha sin adornos.** A dos días del cierre, el bloque de rango 2 no tiene
método externo disponible. Las palancas vivas son las tres que ya están en cola: **F57**
(fórmula, msbuddy 2.1), **G58** (FIORA en las ciegas) y **X55** (cruce de polaridad), más la
elección final entre A y B. No voy a seguir proponiendo entrenamientos nuevos para este plazo.

## Fuentes

- SF-Matching: http://www.bork.embl.de/Docu/sf_matching/ y preprint
  https://www.biorxiv.org/content/10.1101/573790v1.full.pdf (*Bioinformatics*, 2019).
- MS2MetGAN: https://arxiv.org/html/2603.13342v1
