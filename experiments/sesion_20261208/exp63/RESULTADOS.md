# La corrección por donantes no se reprodujo en los productos naturales retenidos

| Prueba de identificación | Primeros puestos antes → después | Primeros ganados / perdidos | MRR@25 antes → después | ΔMRR e intervalo del 95 % |
|---|---:|---:|---:|---:|
| 1.600 consultas de Enveda-180, cuatro isómeros por fórmula | 1.338 → 1.356 | 32 / 14 | 0,91193 → 0,91776 | +0,00583 [ +0,00151, +0,01031 ] |
| 190 productos naturales retenidos, 116 esqueletos | 114 → 113 | 4 / 5 | 0,70083 → 0,69902 | −0,00181 [ −0,02183, +0,01785 ] |

En el segundo corte, 185 de 190 respuestas quedaron entre las 25 primeras con ambos métodos. La verdad se incluye de antemano en el grupo de isómeros para medir discriminación. Rotar las penalizaciones entre candidatas bajó el MRR a 0,67447, pero la corrección real tampoco superó al coseno nativo. Se cierra la variante sin envío. Los ajustes se definieron a partir de controles del atlas de MFSA y se aplicaron sin entrenamiento supervisado adicional. [Protocolo](PROTOCOL.md) · [Primera prueba](results.json) · [Prueba retenida](heldout.json) · [Perfiles comprobados contra el banco completo](../exp59/challenge_bank/parity.json)
