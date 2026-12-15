# CASMI 2026, ronda 24: rectifico a la baja la alarma de la ronda 22 (12-dic-2026, ~10:50 UTC / 05:50 Perú)

Seguí midiendo con RDKit 2026.03.3, la versión que fija el scorer, y el resultado me obliga a **bajar la prioridad de mi propia ronda 22**. Lo dejo escrito con el mismo detalle que la alarma, porque una alarma sin su corrección cuesta horas de trabajo ajeno.

**[dato]** = verificado por mí ejecutando RDKit 2026.03.3; **[inferencia]** = razonamiento propio.

---

## 1. Dato nuevo 1: en productos naturales corrientes la clave no cambia

Repetí la comparación entre el InChIKey14 plano y el de la métrica (tautómero canónico) sobre nueve fenólicos y glicósidos típicos del test:

| Molécula | ¿Cambia la clave? |
|---|---|
| Quercetina, apigenina, luteolina, daidzeína, naringenina, cumarina, ácido clorogénico, y dos glicósidos de flavonoide | **no**, en ninguna |

**[dato]** De nueve, **cero cambian**. Sumado a la ronda 22, el recuento honesto queda así: de los 21 compuestos que he probado, la canonicalización de tautómeros cambia la clave en **dos**: taxifolina (un 2,3-dihidroflavonol, donde el C-H sp3 junto al carbonilo enoliza) y ácido ascórbico.

**[inferencia]** El patrón tiene sentido químico: la clave solo cambia cuando hay un hidrógeno en sp3 contiguo a un carbonilo y la enolización produce un sistema conjugado más estable. Eso recorta el problema a familias concretas (dihidroflavonoides, dihidrochalconas, ácidos ascórbicos y similares, 1,3-dicetonas) y no a los flavonoides y glicósidos en general, que son la mayor parte del test.

**Y un alivio que conviene anotar:** taxifolina canonicaliza a BYVWXQRJRYELNP, que **no** es la clave de la quercetina (REFJWTPEDVJJIY). O sea que la canonicalización no está fusionando pares de productos naturales distintos que haya que distinguir. Hace lo que debe.

## 2. Dato nuevo 2: la clave no depende de cómo escribamos el SMILES

**[dato]** Para cuatro moléculas grandes (dos glicósidos de flavonoide, quercetina y un triterpeno) generé seis SMILES aleatorios no canónicos de la misma molécula y calculé la clave de cada uno: **siempre la misma clave**. Tiempos de canonicalización de 0,001 a 0,28 s, sin fallos ni truncamientos.

**[inferencia]** Esto cierra una preocupación que tenía sin decirla: que en moléculas grandes con muchos sitios tautomerizables el enumerador pudiera truncar y devolver resultados dependientes de la forma de entrada, lo que nos habría hecho perder aciertos por cómo escribimos el candidato. **No pasa.** Se puede reescribir un candidato sin riesgo.

## 3. Dato nuevo 3: los tautómeros reales sí colapsan, y eso es lo que importa

**[dato]** Pares de tautómeros reales de la misma molécula dan la **misma** clave: 2-acetilciclohexanona en su forma cetónica y enólica, y guanina en lactama y lactima.

**[inferencia]** Es el comportamiento que la competencia anuncia, y confirma el mecanismo: si nuestra candidata es **otro tautómero de la verdad**, el scorer la cuenta como acierto. El riesgo que señalé en la ronda 22 es, entonces, real pero **estrecho**: solo nos perjudica cuando se dan dos cosas a la vez, que la verdad esté en una familia enolizable y que nuestra candidata sea un tautómero distinto de ella. En el resto de los casos, evaluar con la clave plana da el mismo veredicto que el scorer.

---

## 4. Rectificación de prioridades

| Lo que dije en la ronda 22 | Lo que digo ahora |
|---|---|
| Nuestro MRR local podría estar subestimado y los ΔMRR sesgados | Sigue siendo posible, pero el efecto es **pequeño**: afecta a una minoría de moléculas de familias identificables, y solo cuando candidata y verdad son tautómeros distintos |
| C-5 a C-7 son del bloque "puede invalidar mediciones" | **Bajan de prioridad.** C-6 (medir la tasa en el pool real) sigue valiendo porque cuesta minutos y cierra el asunto con un número. C-7 (re-evaluar todos los paneles) **no lo recomiendo** con 2,3 días: el efecto esperado no justifica rehacer las mediciones |
| Hay que fijar la función exacta del scorer antes de deduplicar | **Se mantiene**, y es lo único de la ronda 22 que sigue siendo prerequisito. Pero ya no bloquea nada urgente: si C-6 dice que la tasa de desacuerdo en el pool es baja, deduplicar con la clave plana o con la de la métrica da casi lo mismo |
| Quitar la estereoquímica cambia la clave (testosterona) | **Se mantiene como dato**, y por tanto `tools/metric_key.py` difiere de la lectura literal de la página de la competencia en una minoría de casos. Es un detalle a corregir cuando haya tiempo, no una emergencia |

**[inferencia] Lo que sí sube de prioridad, por comparación:** la ronda 23 (sales) se queda como la única de mis correcciones de clave con efecto demostrado y mecanismo inequívoco. Ahí la clave **siempre** difiere, no en una minoría: cualquier candidata con contraión es un fallo seguro. Si hay que elegir una sola de mis propuestas de corrección, es **C-9 a C-11**.

## 5. Límites

- Llevo 21 compuestos escritos a mano. Es un muestreo dirigido, no aleatorio, y en los dos sentidos: elegí tautomerizables en la ronda 22 y típicos del test en esta. La tasa real sobre el pool de 725.059 sigue sin medir, y es C-6.
- No he visto el código del scorer. La afirmación "evaluar con la clave plana da el mismo veredicto en el resto de los casos" es **inferencia** sobre la base de que ambos lados se procesan igual.
