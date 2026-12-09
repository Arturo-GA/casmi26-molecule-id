# Tres omisiones recuperadas en la confirmación

En 52 consultas distintas de las del piloto, con todas las ventanas completas, la política del atlas recuperó **3 de las 12 identidades omitidas y perdió cero**. El control con el espectro de otra molécula recuperó dos de esas mismas tres. La diferencia de MRR@25 fue +0,00534 contra la lista inicial y +0,00119 sobre el donante. [Resultados por consulta](results.json) · [Predicciones congeladas](prediction_freeze.json) · [Verificación de las 47 ventanas nuevas](../exp61/atlas/confirmation/verification.json)

| Fuente | Consultas | Omisiones | Omisiones presentes en el atlas | Aciertos añadidos con espectro real | Aciertos añadidos con donante |
|---|---:|---:|---:|---:|---:|
| Rypar | 8 | 2 | 1 | 0 | 0 |
| CIeaD | 8 | 1 | 1 | 0 | 0 |
| Myco | 8 | 2 | 2 | 0 | 0 |
| MFSA | 28 | 7 | 4 | 3 | 2 |

Los tres rescates son daphnepeduninas del mismo estudio. D y F tenían ventanas del atlas de 18 y 13 conectividades y entraron con ambas señales. La referencia local también tenía listas cortas para ambas y las nuevas propuestas alcanzaron los puestos 9 y 8. **Daphnepedunin C** fue la diferencia. El espectro real la puso segunda entre 168 estructuras, frente al puesto 47 con el donante, y la lista final la incluyó en el puesto 24. La regla de una sola incorporación por consenso con Full1 recuperó únicamente F, también con el donante. En las otras tres colecciones, cuatro de las cinco omisiones tenían su estructura en el atlas y ninguna llegó siquiera a sus 25 primeras. [Política fijada](PROTOCOL.md) · [Puntuación](rank.py) · [Recuento de ganancias y pérdidas](assess.py)

En un análisis posterior repetimos el ranking con los diez donantes elegibles más próximos en masa para cada molécula de MFSA. Nueve de diez recuperaron D, seis de diez recuperaron F y ninguno recuperó C. Los rangos de C con los diez donantes fueron de 12 a 168, frente al puesto 2 con su propia medida. El promedio de rescates al elegir esos donantes fue 1,5 sobre siete omisiones. Los diez controles proceden de la misma colección y esta comprobación emplea los resultados ya abiertos. [Controles y puntuaciones](mfsa_ten_donor_results.json)

MFSA utiliza como referencia el control Full1 local con Exp19. El replay completo de 0,531 en ese panel es una comprobación distinta. Tampoco basta con descargar solo las fórmulas más frecuentes de un catálogo público pequeño. Al seleccionar 500 fórmulas a partir de 151.444 conectividades de productos naturales, se cubrirían solo dos de las 28 consultas de MFSA confirmatorias. Con las primeras 5.000 se cubren once. Estas coberturas son límites previos a la selección de candidatos. [Alcance del control local](../exp29/local_control/RESULTADOS.md) · [Cobertura de una caché offline](offline_coverage.json)

Con las ventanas originales de PubChem y un control Full1 más amplio, H, D y F ya figuran en los puestos 7, 11 y 3. C permanece fuera, en el puesto 41 o 42 según qué catálogos se unan, y el atlas la devuelve en el 24. El cambio de comparador también crea nuevas omisiones. En las 28 consultas de confirmación ese control omitía ocho respuestas, la regla de tres plazas recuperó seis y expulsó a edgeworthianin G del puesto 25. El donante recuperó una y expulsó la misma. En las ocho consultas piloto el control omitía cinco y la regla no recuperó ninguna. Estos resultados miden sensibilidad retrospectiva a la base y quedan pendientes del replay de 0,531. [Comparadores de disponibilidad y comprobantes](native_mfsa/README.md)

De los 250 productos naturales de ejemplo publicados por Enveda, ninguno compartía uno de los 26 esqueletos genéricos de MFSA y uno compartía fórmula. Treinta y siete estaban dentro de su intervalo de masa neutra, 518,29–1.010,39 Da, y quince de esos 37 tenían espectro desprotonado. Las proporciones de la prueba oculta siguen siendo desconocidas. [Censo de ejemplos Enveda](public_scope.json)
