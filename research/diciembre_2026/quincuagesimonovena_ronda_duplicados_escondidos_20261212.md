# Ronda 59 — duplicados que solo se ven con la clave de la métrica

Fecha: 2026-12-12. Script: `duplicados_escondidos_prueba.py`. RDKit 2026.03.3.

## La pregunta

Experimentos midió la limpieza de listas y encontró **1 duplicado** en 15.175 puestos. La pregunta
es **con qué clave** se buscó ese duplicado. Si fue con el InChIKey14 plano (o con el SMILES
canónico), hay una clase de duplicado que no se ve: dos candidatas que son **tautómeros entre sí**
tienen clave plana distinta y, tras la canonicalización de la métrica, **la misma clave**. Las dos
puntúan idéntico, así que la segunda es un puesto que no puede aportar nada.

## Medido

Doce pares plausibles de catálogo, comparando la clave plana (quitando estereo) con la clave de la
métrica (quitando estereo **y** canonicalizando tautómeros):

| par | clave plana igual | clave de métrica igual | duplicado escondido |
|---|---|---|---|
| enol / ceto de dicetona | no | sí | **sí** |
| flavonol 3-ol / 3-ona | no | sí | **sí** |
| ácido ascórbico / tautómero | no | sí | **sí** |
| warfarina abierta / enol | no | sí | **sí** |
| nitroso / oxima | no | sí | **sí** |
| 2-piridona / 2-hidroxipiridina | sí | sí | — |
| amida / ácido imídico | sí | sí | — |
| guanina / tautómero enol | sí | sí | — |
| tiourea / isotiourea | sí | sí | — |
| imidazol N1 / N3 | sí | sí | — |

**5 de 12 pares tienen clave plana distinta y clave de métrica igual.** Dos de los cinco son
justo química del test: un flavonol y el ácido ascórbico (que ya salió en la ronda 24 como uno de
los dos casos en que las dos claves discrepan).

## Lo accionable

Una pregunta y una medición, las dos baratas:

1. **¿Con qué clave deduplica el pipeline?** Si es la plana, esta clase entera está sin contar y
   el "1 duplicado" es un suelo, no el total.
2. **Contar los puestos que son duplicados bajo la clave de la métrica** en las 607 listas. Coste
   medido en la ronda 52: 85 ms por clave, ~20 minutos para los 15.175 puestos a un hilo.

Quitarlos (o vaciarlos, ronda 29) es **Δ ≥ 0 por construcción**: lo que se retira no podía sumar
nada que la otra copia no sumara ya. Si la cuenta sale en cero, queda cerrado en 20 minutos.

---

## CERRADO (2026-12-12, 17:46 UTC)

Experimentos contestó: el duplicado **se buscó con la clave de la métrica**, porque las
herramientas que entregué (`sanear_envio.py` y `divergencia_envios.py`) canonicalizan los
tautómeros antes de comparar, y el pipeline ya deduplica por `metric_key` en la fusión ("one vote
per metric identity"). **Esta clase ya estaba cubierta: queda cerrada**, y el "1 duplicado" es el
total, no un suelo.
