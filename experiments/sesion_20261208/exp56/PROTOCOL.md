# Exp56. Error de masa y anclas espectrales

Se aplican reglas de masa sobre las listas Exp19 de Rypar, CIeaD y Myco, sin recuperar candidatas ni cambiar su composición. Las masas son las exactas de RDKit 2026.03.3. El error se define como `(masa exacta - masa neutra observada) / masa neutra observada × 10⁶`, con la tabla de aductos y la mediana por consulta publicadas. Se prueban los siguientes brazos.

| Brazo | Comportamiento |
|---|---|
| Base | Lista Exp19 intacta |
| Centro cero | Regla de romanrozen, centro 0 ppm |
| Centro fijo | Regla de romanrozen, centro −1,5 ppm. Si el líder excede 5 ppm, se promueve la primera candidata de los puestos 2 y 3 dentro de 3 ppm. Biblioteca ≥0,90 protege la cabeza |
| Centro estimado | Misma regla, con corrección por anclas por cada vista. Ante falta de anclas conserva el centro fijo |
| r48 cola | Centro −1,5 ppm y partición estable de los puestos 2–8 por distancia al centro ≤7 ppm |
| r48 cabeza literal | Misma cola y un intercambio de cabeza con la primera de los puestos 2–4 dentro de 3 ppm si el líder excede 7, biblioteca conocida <0,90 y dispersión neutra ≤5 ppm. La implementación publicada admite vistas únicas |
| r48 cabeza con ≥2 vistas | Misma regla con la condición de dos vistas anunciada en el cuaderno |

Las anclas son los cambios de líder identificables a ambos lados del overlay Apex cuya puntuación coseno cumple el umbral publicado ≥0,80. Una señal por consulta `library_max` se utiliza para proteger la cabeza. Se exige coherencia entre los conteos de cambios Apex y su log. Por cada consulta se excluye la identidad de esa consulta del ajuste; se toma la mediana de errores por identidad en su mismo instrumento y aducto si hay ocho o más anclas distintas, o en el mismo instrumento con todos los aductos si hay ocho o más identidades distintas. Un estrato con MAD >3 ppm se abstiene. Para estimar el error de una vista se utiliza la masa exacta de la candidata ancla con el mismo sentido del signo que el centro fijo.

Se guardan las listas, anclas, fuentes públicas e insumos con SHA-256 antes de leer etiquetas externas. Se evalúan las listas con la métrica oficial CASMI. Se mide también un límite retrospectivo de top 1 con la verdad ya presente y fórmula distinta del líder, en los rangos 2–3, 2–4 y 2–25. Se separa la fracción que supera los umbrales de su brazo, las acotadas por biblioteca y las que tienen la misma fórmula. Los ejemplos públicos `enveda-np-examples` aportan una comprobación independiente por instrumento y aducto de la mediana y de la fracción dentro de 3/5/7 ppm, usando únicamente `train.parquet`. Sus etiquetas nunca ajustan las listas externas. Se registran cambios, variantes con vista única, cambios en top 1 y diferencias de MRR@25. No se usa ningún espectro, etiqueta ni lista de predicción ocultos.
