# Huella experimental y confirmación de recombinaciones

El generador de anillos es el de Exp36. Las etiquetas de Rypar ya revelaron que llega a seis estructuras ausentes como parejas en el catálogo. Eso convierte a Rypar en panel de desarrollo para esta extensión. Las reglas se fijan antes de calcular huellas o posiciones de esta versión.

Se puntuará cada pareja de anillos en la ventana de 10 ppm con la huella FPNet Full1 del espectro completo, mediante el producto escalar original del modelo y sus 10.226 bits. Se conservarán las 12 mejores y las primeras tres candidatas del control íntegro como rivales de confirmación. El control de espectro usará los logits de la consulta donante prefijada en Exp36. Las posiciones y las estructuras se congelarán antes de evaluar etiquetas.

La regla primaria exige una vista protonada y que el líder de FPNet entre los 12 candidatos y los tres rivales sea también el líder único al comparar el espectro observado con ICEBERG público a tres energías. Una identidad repetida cuenta una vez. Si falta del top 25 se inserta en el puesto 25. Se puntuará también el ganador de FPNet solo, y la misma búsqueda con logits de un espectro vecino. Se anotarán los rangos individuales y los empates, así como cuántos fallos de base llegan al corte de 12. Se comparará con la base y con Exp19 en todos los paneles.
