# CASMI 2026: recursos nuevos dentro de Kaggle (12-dic-2026, ~03:00 UTC / 11-dic 22:00 Perú)

Alcance: foro, notebooks públicos y datasets de la comunidad. Papers, tesis y bases externas los cubre otro hilo. Se marca **[L]** lo leído y **[I]** lo inferido. Notas crudas: `notas_crudas.md` en esta carpeta.

Nada de esto se ha medido aún con nuestro pipeline. El foro tiene mucho ruido de agentes, y un participante propone abiertamente inyectar instrucciones en los posts (765292), así que todo se tomó como dato.

## 1. Lo más útil, en orden

| # | Recurso | Qué es [L] | Por qué importa [I] | Cómo medirlo |
|---|---|---|---|---|
| 1 | `amca2892/casmi26-glacier-next-v5x2-rankers` | LightGBM lambdarank, 3 semillas, 87 rasgos. Entre ellos están `is_pubchem` y una familia `edit_*` (edit_modcos, edit_mod, edit_add, edit_product, mol_edit_best, edit_grp_hc_rank…). | Es un reranker aprendido que sabe si el candidato es una "edición" generada y si está en PubChem. Así se decide cuándo un candidato fuera de PubChem sube. El anfitrión confirmó que la clase 3 no está ni en PubChem ni en COCONUT (742274). Nosotros insertamos la VT con reglas fijas. | Añadir `is_pubchem` / `is_generated` y el coseno modificado al análogo como rasgos de posición de la VT. Validar en el panel Q-1 (clase 3 construida). |
| 2 | `raykkretzschmar/casmi26-gen-v12-rrkm` (CC0, 188 MB, 385 descargas) | Modelo forward estructura→espectro "CombFrag-GNN-DAG". Usa GINE más un DAG de fragmentación combinatoria, con 14 canales iónicos. Está condicionado por aducto, CE, polaridad, `is_tims` y m/z del precursor. Construido sobre el kit jnliang v10. Trae 4 checkpoints. | Es el tipo de componente que SpectraAI declara como su único extra: un forward condicionado a timsTOF. No hay métricas publicadas ni notebook que lo use. | Usarlo como scorer de isómeros adicional en la fusión de rangos 2–25. Antes hay que verificar con qué datos se entrenó (riesgo NIST desconocido). |
| 3 | `c0nn1e/casmi26-spectrum-scorer-np4ens` | Dos scorers estilo sanpier con productos naturales ×4, entrenados solo con train. Según el autor, en el panel NP: MRR 0,568 frente a 0,386 de v80. Con señuelos COCONUT: 0,430 frente a 0,227. Al mezclarlo 1:1 en el público bajó de 0,509 a 0,493. | Señal NP fuerte si entra con peso bajo. | Scorer z-normalizado con peso 1:3 o 1:9, solo en los rangos 2–25. **Ya enviado al hilo de experimentos.** |
| 4 | Anfitrión, 750684 | "You are welcome to use more recent updates of the data sources used in train.parquet". | Permiso explícito para versiones nuevas de MassBank, GNPS y MSnLib. Ya estaba propuesto (E-B, cuarta ronda). Este es el respaldo formal. | Ver E-B. |
| 5 | PubChemLite 2026-11-27 (zenodo 24777699) | Es una versión más nueva que la 3.3.0 que citan otros (765431). | Solo sirve para la clase 2. | Comprobar si añade candidatas frente a nuestro pool actual. |
| 6 | `dankuomu/casmi26-iter17mh4mass` (11-dic, sin puntaje) | Iter17 0,532 más "[M+H]+ PubChem return": en consultas solo [M+H]+, se reinsertan desde el rango 4 los 2 primeros candidatos del canal PubChem que quedaron fuera del top 25. Además MASS-TOP8. | Es barato, pero no tiene evidencia en LB. | Opcional, en local. |
| 7 | MASS-TOP8, exclusión de ejemplos publicados, desbloqueo de rank-1 en same-formula | Ver la ronda 1. La auditoría de cosmorin da a MASS-TOP8 +0,0011 con IC [0, +0,0028]. | Ganancias pequeñas. | **Ya enviados.** |
| 8 | `oxfffs/casmi26-p2-clean-speclib` (CC0, 108 MB, 11-dic) | Biblioteca espectral experimental "Zero NIST": 489.089 espectros y 200.439 IK14 únicos. Fuentes: own_extclean 258 k, open_msms 163 k, gnps_cc0 62 k y zenodo_top128 5,7 k. Incluye 12 aductos (264 k [M+H]+, 54 k [M-H]-). | Si trae IK14 con espectro que no están en nuestra extlib ni en train, se recuperan directo por coseno. No reconozco "open_msms" ni "zenodo_top128" en nuestras fuentes. | Cruzar sus IK14 con extlib + train y con los top-25 del test visible. Es barato. |
| 9 | `saiprakashnayak/casmi26-dreamsfp-d3-full` (CC BY 4.0, 486 MB), espejo de `adororay/…` | DreamsFP: backbone DreaMS más condicionamiento por aducto, polaridad y CE, y una cabeza de huella de 10.226 bits. Tiene la misma interfaz que `casmi.fpnet.FPNet`. Trae `history.json`. | Es un reemplazo directo del FPNet fold-safe, con preentrenamiento DreaMS. El notebook viejo de wangpenghua ya menciona "DreamsFP views", así que **puede estar ya en el stack**. | Primero confirmar si el 0,531 lo usa. Si no, probarlo como scorer de huella extra. |

## 1b. Ronda 5: riesgo de cumplimiento y elección de finales

- **(L) Regla de reproducibilidad del host** (hilo 750330, Marie Killian): se pueden usar checkpoints públicos, pero el equipo es responsable de que el código de entrenamiento y los datos permitidos estén disponibles y la solución sea reproducible. El checkpoint más usado (prvsiyan fp-models-v2) tiene el vínculo comando↔pesos marcado como no probado por su propio autor.
- **(L, de segunda mano) Cobertura entre finales**: según Marco Pereira, el host respondió el 22-nov que descalificar una final no arrastra a la otra. Él elige "mejor artefacto + uno sin pesos de terceros". (I) Para nosotros: si las dos finales comparten los mismos pesos de terceros, comparten el riesgo.
- **(L) Plantilla de procedencia**: annapakhaliuk/casmi26-reproducibility-package documenta cada archivo (witness retrain de prvsiyan, GLACIER/ICEBERG bit-idénticos al release oficial, PubChemLite reconstruido desde Zenodo). Sirve como modelo si piden el código tras el cierre.
- **(L) Calibración de validación local**: un holdout disjunto de 300 moléculas da 0.7353 al stack 0.531. (I) Las ganancias locales sobrestiman; una molécula pública vale ~0.0077 según Marco, ~0.0038 por un salto 2→1 según cosmorin.
- **(L) LB**: top 0.591; oro visible ≥0.575.

## 2. Qué no sirve (para no gastar envíos)

- **Perillas del swap neural rank-1** [L, banany338 v1–v8]: CAP 20, LIB_GUARD 0,70 y AGREE 3/4 dan las tres 0,531, sin cambio. Con CAP 40 baja a 0,527.
- **VT gigante** [L]: `zz3t3rn41/peaks-to-structures-v12` usa un "Virtual NP Tier" de 47,7 M estructuras y saca 0,516 público, por debajo de la base.
- **wuliaokaola (n.º 5)** [L]: sus `midx2-*` son reconstrucciones de cumplimiento del paquete público, incluida la VT. La tabla NP es un placeholder.
- **Disclosures** [L]: los que abrí son de equipos en los puestos 1557–5018, sin nada técnico nuevo. La excepción es UltraMS (preentrenado en GNPS/MassIVE, de un equipo en el puesto 1957).
- **Composición del test** [L]: el anfitrión no publicará las clases (750684). Lo único firme es que la clase 3 no está en PubChem ni en COCONUT (742274).

## 3. Lo que sigue abierto

- Ronda 5 descartó: dennis6886 parent spectrum (ya en linaje VT), gaozheng123 mqs10 (copia 0.531), pestaña Models (≤0.447), lbophc/v5-full-artifacts (no existe).


- No hay información pública del n.º 1 (0,591), de Shehab, de Terry ni de pjmathematician. Solo comentarios sociales.
- El reranker de amca2892 no trae código de rasgos. Habría que reconstruir las definiciones de `edit_*` a partir de los nombres.
- Falta revisar los disclosures restantes (765343, 765367, 765380, 765453, 765470, 765482, 765560, 765609, 765748, 765782 y otros) y los datasets `harrystalin/v10-prep` y `lbophc/v5-full-artifacts`.
