# Ronda 42 — Centrado de masa por aducto y fusión aprendida
2026-12-12 · hilo de investigación · fuentes externas + lectura del propio stack

## 1. Fuentes nuevas de esta ronda

**(a) MS-AGG**, arXiv 2611.40614 (HassounLab), código MIT en `HassounLab/MS-AGG`.
Aprende a *agregar* puntajes de anotación ya existentes (FLARE, JESTR, ICEBERG) más 16
rasgos derivados (similitud de huella predicha; vecindario molecular centrado en la
consulta; vecindario espectral centrado en el candidato; vecindario conjunto
espectro-estructura). Los modelos de anotación quedan congelados; sólo se entrena el
agregador. Cuatro agregadores comparados: lineal por pares, MLP, LambdaMART (LightGBM),
YetiRank (CatBoost). Ajuste en el 90 % de las consultas de validación, selección por
Hit@1 en el 10 % restante.

Dato: MassSpecGym, pools por fórmula — LambdaMART **46.98 ± 0.21 % Hit@1** frente a
**35.94 %** de ICEBERG, la mejor herramienta individual. Regresión logística puntual
(pointwise) **40.38 %**. Spectraverse/PubChem — MLP 41.73 ± 0.42 % frente a 18.74 %
de FLARE. Ablación: ICEBERG aporta el mayor salto individual (rasgos derivados solos
24.05 % → 44.60 % con ICEBERG → 47.03 % sumando FLARE); JESTR aporta −0.05 puntos, IC
cruza el cero.

Inferencia, no dato: su línea base son herramientas individuales *sin fusionar*; la
nuestra ya es una fusión Z-RRF afinada a mano. La transferencia del salto NO está
demostrada. Lo que sí es nuevo para nosotros es el método: **aprender los pesos de la
fusión en lugar de fijarlos a mano**, con selección por Hit@1 en un corte retenido.
Ninguno de sus 16 rasgos derivados se calcula sin un modelo entrenado (usan el
codificador DreaMS), así que esa parte no es portable sin nuevo cómputo.

**(b) `christianmcb/enveda-casmi26`** (rama `master`), repo público de un tercero sobre
*esta* competencia. Su mejor puntaje es **0.229** en el test oculto, muy por debajo de
nuestro 0.532, así que no es fuente de ganancia directa. Pero contiene mediciones útiles:

- `precursor_error_ppm` del dataset es **sin signo** y oculta un sesgo sistemático del
  instrumento. Recalculando el error con signo desde la fórmula verdadera obtienen un
  **desvío por aducto**: `[M+H]+` **+2.22 ppm, σ 0.87**.
- Centrar la ventana de masa en ese desvío, con semiancho `max(3 ppm, 3.5σ)`:
  MRR 0.1705 → **0.2611** en su corte parecido al test, mediana de candidatos **68 → 33**,
  y la molécula verdadera cae *fuera* de la ventana sólo **0.67 %** de las veces, frente
  a **1.65 %** con una ventana de 10 ppm sin centrar. Es decir: centrar y estrechar
  pierde *menos* verdad que una ventana ancha descentrada.
- Cosine mediana entre 20 y 60 eV de la misma molécula = **0.33** (azar 0.03): hay que
  puntuar cada molécula con todos sus espectros juntos.
- **21 %** de los espectros parecidos al test superan 500 picos.
- Su limpieza **descarta dímeros** — coincide con el aviso de la ronda 41.
- Estimación suya (no medición): ~70 % de las moléculas ocultas no están ni en train ni
  en COCONUT; sólo 12–19 % están en train+COCONUT. Nuestro 0.532 implica un pool mucho
  más ancho (PubChem + extlib), consistente.

## 2. Lectura de nuestro propio stack (dato, `cell_14.py` 359-410 y 440-469)

El canal de masa de la base 0.532 funciona así:

```
_ADD = {'[M+H]+','[M-H]-','[M+Na]+','[M+NH4]+','[M+K]+','[M+CH2O2-H]-','[M+HCOO]-',
        '[M+CHO2]-','[M+Cl]-','[M-H2O+H]+','[M+CH3COO]-'}   # 11 claves
_m_center = MASS_CENTER = -1.5   # ppm, ESCALAR, codificado
_m_free   = MASS_FREE   = 3.0    # banda sin penalización
_m_full   = MASS_FULL   = 8.0    # penalización máxima
_m_w      = MASS_W      = 0.15
```

Tres hechos que salen de ahí:

1. El centro es **una constante global**, no un mapa por aducto. El signo concuerda con
   la medición del tercero (su +2.22 ppm de error de precursor equivale a ≈ −2.22 ppm en
   nuestra convención `masa_candidato − masa_de_precursor`), pero el valor difiere y
   nosotros no distinguimos aductos.
2. La masa es **sólo una penalización de reordenamiento** (más un intercambio de rank-1 si
   el líder está a > 5 ppm y un perseguidor a ≤ 3 ppm). **Nunca estrecha el pool de
   candidatos.** El hallazgo del tercero — que la mayor parte de su ganancia viene de
   tener menos candidatos, no de un mejor modelo — queda sin explotar en nuestro stack.
3. `_eq.adduct.map(_ADD)` da NaN para cualquier aducto fuera de esas 11 claves, la fila se
   descarta, y si una molécula se queda sin ninguna fila válida **pierde por completo el
   prior de masa**. De la lista canónica de Enveda (ronda 41) faltan en `_ADD`:
   `[M+Br]-`, `[M-H4O2+H]+`, `[M+Hac-H]-` (misma masa que `[M+CH3COO]-`, 59.0138, pero
   otra cadena), `[M]+`, `[2M-H]-`, `[2M+H]+`, `[2M+Na]+`, `[2M+FA-H]-`, `[2M+Hac-H]-`.
   Para los dímeros el cálculo sería además incorrecto (el precursor es 2M), así que
   descartarlos es lo correcto; para los monómeros es una pérdida gratuita.

## 3. Propuestas medibles (CPU, sin GPU, sin envío)

**M0 — censo de aductos (minutos).** Contar los aductos literales de las 400 consultas y
cuántas pierden el prior de masa por no estar en `_ADD`. Si son 0, M0 cierra y no se toca
nada. Criterio: número exacto, no estimación.

**M1 — centro por aducto (horas).** Recalcular el error con signo desde la fórmula
verdadera sobre el subconjunto timsTOF/Enveda de train (la única adquisición parecida al
test), por aducto: media y σ. Sustituir el escalar `MASS_CENTER=-1.5` por el mapa y poner
`MASS_FREE ≈ 3σ` por aducto. Riesgo de cobertura: **cero**, sigue siendo penalización.
Criterio de éxito: ΔMRR en el panel 294 con IC95 enteramente positivo, reportado por
panel y contra el control de espectro donante, no sólo el promedio.

**M2 — censo de estrechamiento (sólo conteo, sin riesgo).** Para los 294 del panel y para
las 400 consultas: a cada semiancho centrado (3, 5, 8, 10, 15, 20 ppm), ¿cuántos
candidatos quedan y en cuántas consultas la verdad del panel cae fuera? Es un censo, no
un cambio. Decide si estrechar es viable; si pierde verdad, se cierra con dato.

**M3 — fusión aprendida.** Regresión logística puntual (lo más simple que en MS-AGG ya
supera a la mejor herramienta individual) sobre los puntajes por candidato que el stack ya
produce, ajustada en CIeaD 200 + Myco 51 y probada en Rypar 43, disjunto por panel.
Con 294 consultas y ~15 rasgos el sobreajuste es el riesgo dominante: sin IC95 entero
positivo en el panel retenido, se cierra. Prioridad por debajo de M0-M2.

## 4. Lo que esta ronda NO afirma

No afirma que el +0.11 de Hit@1 de MS-AGG se transfiera a una fusión ya afinada. No afirma
que el +0.09 de MRR del centrado del tercero se transfiera a nuestro pool, que es mucho
más ancho y donde la masa ya penaliza. No afirma que estrechar la ventana sea seguro: eso
lo decide M2. El 0.229 del repo público no es evidencia de calidad de su método frente al
nuestro, sólo de que sus mediciones internas están documentadas y son auditables.
