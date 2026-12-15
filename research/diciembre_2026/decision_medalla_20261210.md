# Cómo maximizar la probabilidad de medalla con dos envíos finales (10-dic-2026)

## 1. La aritmética del empate (datos del tablero del 9-dic, 7.205 equipos)
- **[dato]** Hay 1.207 equipos en exactamente 0,531 y 276 por encima. Medallas en Kaggle con más de 1.000 equipos: bronce hasta el 10 % (puesto ~720), plata hasta el 5 % (~360), oro hasta 10 + 0,2 % (~24).
- **[dato]** Los empates se ordenan por fecha del envío. Nuestro 0,531 es del 8-dic, por eso hoy figuramos en el puesto 1.176. Las copias literales del notebook 0,531 tendrán exactamente el mismo puntaje privado, así que **quedarnos en 0,531 = sin medalla**.
- **[inferencia]** Superar la base en el privado por cualquier margen, aunque sea +0,0002, nos pone por encima de todo el bloque de copias. Eso deja el puesto entre ~150 y ~400 según cuántos de los 276 de arriba se caigan en el privado: zona de bronce o plata.
- **Conclusión:** el objetivo no es la mayor ganancia esperada, sino **la mayor probabilidad de que la diferencia en el privado sea positiva**. Kaggle puntúa el privado con **el mejor de los dos envíos elegidos**, así que conviene combinar uno muy seguro con uno de más techo.

## 2. Cuándo confiar en un cambio de primer puesto
- Un cambio de primer puesto mueve ±0,0018 por molécula en el privado (~276 moléculas). En el público, Exp64 dio 0,522 frente a 0,531: unos 2 primeros puestos netos perdidos de ~125. Los cambios de cabeza **no transfieren** de forma fiable desde los paneles, y su signo en el privado es casi una moneda al aire.
- Un rescate en la cola (puestos 23–25) suma +0,00015 por molécula, y solo resta si desplaza una respuesta que ya estaba en 23–25. **[dato]** En los replays de 0,531, 4 de 294 respuestas están en 23–25 (1,4 %). **[dato]** En EXP93, "Exp19 solo cola" da +0,0003 con p(negativo) = 0 en los 357 del panel, en los tres escenarios.
- **Regla propuesta:**
  - En el envío seguro, ningún cambio de cabeza. Solo inserciones en la cola, y solo en listas donde la candidata desplazada del puesto 25 no tenga evidencia propia.
  - En el envío de techo, cabeza solo con FRNet protegido (biblioteca ≥0,8 intacta). Los cabezales de Exp19 quedan fuera, porque son los que rompen los primeros puestos de clase 1.
  - Una promoción nueva (GLACIER afinado, semillas de FRNet) entra solo si coincide con FRNet en el mismo ganador. No se ajusta ningún umbral nuevo: con ~25 eventos no hay estadística que lo sostenga.

## 3. Propuesta de finales
1. **Seguro:** base 0,531 + Exp19 solo cola (+ RRC2 si ya está empaquetado). Positivo si se da al menos un rescate en la cola en el privado sin desplazar nada.
   - **[inferencia]** Con 2–3 rescates por 357 en los paneles, se esperan ~1,5–2 en 276 si transfiere. P(al menos 1) ≈ 0,75–0,85 con Poisson. Si los paneles sobreestiman, baja.
2. **Techo:** FRNet protegido + cola (brazo 1, o Exp64 sin los cabezales de Exp19), y GLACIER afinado como voto confirmatorio solo si llega validado a tiempo.

**Objeción más fuerte:** el envío seguro depende de que los rescates de cola de los paneles (estándares y extractos) aparezcan en moléculas del privado. Si el privado tiene ~50 % de clase 3, muchas respuestas ni siquiera están en los catálogos, y puede quedar en exactamente 0,531. Por eso conviene sumar a la cola todas las fuentes independientes sin pérdidas (Exp19 + RRC2): cada rescate adicional sube P(Δ > 0).

## 4. Adenda del 10-dic, 03:40 UTC: qué ramas quedan

**Lo que hacen los de arriba:** después de leer el foro completo, los perfiles y los datasets de los 40 primeros, no hay ninguna línea pública nueva y defendible que quepa en 4 días. La única pista concreta (SpectraAI, modelo estructura → espectro afinado) ya se probó con GLACIER y no superó la base. Mi conclusión honesta: no hay otra línea con evidencia. Los que suben de 0,531 en el público lo hacen con capas propias pequeñas o con ruido del tablero de ~125 moléculas.

**Fuentes independientes y sin pérdidas que aún pueden sumarse a la cola** (para subir P(≥1 rescate)):
1. **Reserva de la fusión del propio 0,531, brazo Engine 2** (`research_wide/reserve_fusion.py`, `fusion_reservation_summary.json`, 8-dic). Toma la primera identidad de Engine 2 que estaba en prefusión y en el overflow, pero no en la lista final, y la pone en el puesto 25.
   - Resultado: 1 rescate fuera del diseño (deoxyarbutin, CIeaD) y 0 pérdidas en los 294.
   - No se cruzó con la cola de Exp19 y no estaba en los finales.
2. **Mismo mecanismo, brazo PubChem:** 2 rescates (eupalinolide O, citicoline), pero son los dos casos que motivaron el diseño. En las otras 198 consultas da ΔMRR 0 y 0 pérdidas. Evidencia débil.
3. Las identidades rescatadas por estas reservas son distintas de las de Exp19 (angustone B, acevaltrate, aspidin BB, erinacine B). La unión pasaría de 4 a 5–7 rescates en 294 sin pérdidas medidas, con P(≥1 en el privado) algo mayor. Las candidatas ya salen del propio notebook 0,531, así que no hay que cargar modelos.
   - **Costo:** medio día: unir las dos colas (Exp19 en 23–25 y la reserva en 22 o en el hueco libre) y verificar en los replays.
   - **Objeción:** son rescates de 1 a 3 moléculas en paneles de estándares. Si el privado está cargado de clase 3, pueden no aparecer, y la reserva ocupa una plaza más de la cola (riesgo: 1 de 294 respuestas está en el puesto 22).
