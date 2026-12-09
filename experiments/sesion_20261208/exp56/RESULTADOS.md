# Exp56. Calibración por masa después de Exp19

Ninguna regla cambió el rango de la verdad en las 294 consultas. El MRR@25 oficial quedó en 0,315402 para Rypar, 0,465889 para CIeaD y 0,357639 para Myco. En 135 de los 136 errores de líder con la verdad en la lista, el líder y la verdad tenían la misma fórmula. La única excepción fue Deoxaphomin B en el puesto 14 de Myco. Entre los puestos 2 y 4, donde las reglas pueden promover una estructura a líder, el margen observado por fórmula fue cero. [Protocolo](PROTOCOL.md) · [Resultados oficiales](results.json) · [Manifiesto previo a etiquetas](freeze.json).

| Regla | Rypar, 43 | CIeaD, 200 | Myco, 51 |
|---|---:|---:|---:|
| Centro fijo −1,5 ppm, listas cambiadas | 0 | 0 | 0 |
| Centro cero, cambios de líder | 0 | 1 | 1 |
| Centro estimado, cambios de líder | 0 | 1 | 0 |
| r48 cola y r48 cabeza, listas cambiadas por cada regla | 0 | 6 | 5 |

Los cambios de líder de centro cero y centro estimado movieron un error por otro. Las variantes r48 hicieron cero cambios de cabeza, con la guarda literal y con dos vistas exigidas. La regla V8 original ya había hecho 3, 5 y 3 promociones de líder durante los replays `.531`, antes de Exp19. [Rypar](../exp03/base531/results/casmi26-exp03-base0531-20261207.log) · [CIeaD](../exp03/base531/ciead/results/casmi26-exp03-ciead-base0531-20261207.log) · [Myco](../exp07/base531/results/casmi26-exp07-myco-base0531-20261207.log).

## Qué se publicó en r48

Las tres descargas tienen las mismas primeras 41 celdas. `ours` y `smoke` tienen el mismo código ejecutable también en la última celda, con comentarios que citan cifras offline diferentes. Ambos ordenan de forma estable los puestos 2–8 para favorecer los candidatos a ≤7 ppm del centro fijo −1,5. `lead` añade un intercambio de cabeza con la primera candidata de rango 2–4 dentro de 3 ppm cuando la cabeza se aleja más de 7 ppm, la señal de biblioteca existe y es <0,90, y la dispersión de masa neutra es ≤5 ppm. Su implementación asigna dispersión cero a una única vista válida. En los tres registros públicos, `MASS-TOP8` solo ejecutó el autotest y conservó los bytes previos. El 0,539 de la cuenta no permite atribuir mejoras a estas celdas. [lead](https://www.kaggle.com/code/hewulayu/casmi26-mass-top8-lead) · [ours](https://www.kaggle.com/code/hewulayu/casmi26-mass-top8-ours) · [smoke](https://www.kaggle.com/code/hewulayu/casmi26-mass-top8-smoke) · [Recibos y fuentes locales](../research_wide/leaders_1208/r48).

Las 882 listas de los tres brazos r48 coincidieron con las que genera la función de ranking extraída del cuaderno público al activar las guardas de cada brazo. Se verificaron por SHA-256 los 34 insumos y las tres salidas selladas. [Manifiesto](freeze.json).

La regla de romanrozen usa exclusivamente los puestos 2–3, establece el corte de la cabeza a 5 ppm y adelanta la primera candidata elegible conservando el orden relativo de las demás. En el brazo de centro estimado se conserva esa regla y solo cambia la corrección de la masa. [Cuaderno de romanrozen](https://www.kaggle.com/code/romanrozen/0-482-casmi-from-peaks-to-structures).

## Anclas y transferencia a Enveda

La columna `library_max` del replay es constante por consulta y se usa como guarda. Los cambios de cabeza entre los snapshots contiguos a Apex identificaron candidatas concretas con coseno ≥0,80 en 0/43 Rypar, 8/200 CIeaD y 0/51 Myco. Para CIeaD, las 14 vistas de sus ocho anclas van de −0,0106 a +0,0133 ppm. El estimador por aducto o instrumento actúa sobre 298 vistas de CIeaD al excluir la propia identidad. No hubo anclas suficientes en Rypar ni Myco.

| Fuente | Instrumento | Mediana de error por identidad | En ±3 ppm con centro 0 | En ±3 ppm con centro −1,5 |
|---|---|---:|---:|---:|
| Rypar | Orbitrap | +0,0074 ppm | 100 % | 100 % |
| CIeaD | QTOF | −0,0020 ppm | 100 % | 100 % |
| Myco | timsTOF Pro | −0,0016 ppm | 100 % | 100 % |
| Enveda público, 250 identidades | timsTOF | −1,4041 ppm | 88,4 % | 93,6 % |

El censo público usa 1.151 de 1.184 espectros `enveda-np-examples` con los siete aductos compartidos por la política. Los 33 restantes son vistas deshidratadas y las 250 identidades conservan al menos una vista elegible. En las vistas protonadas la mediana fue −2,012 ppm, frente a −0,555 ppm en las desprotonadas. Incluso Myco con instrumento timsTOF Pro tiene precursores casi exactos en este panel. La distribución de errores y el número de anclas impiden inferir una ganancia de calibración para las adquisiciones de Enveda a partir de estos tres replays. [Perfil Enveda](enveda_public.json) · [Perfil retrospectivo por instrumento y aducto](transport.json).
