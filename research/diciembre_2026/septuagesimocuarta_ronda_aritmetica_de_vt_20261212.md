# Ronda 74 — La aritmética de VT: tres escenarios distinguibles con un conteo

Fecha: 2026-12-12. Cuenta propia, a partir de una objeción del hilo del test oculto (su ronda
87). Aquí no hay fuente externa: es álgebra sobre nuestras propias cifras.

## Enunciado corregido

El hilo del test oculto tiene razón en apretar mi frase. Cero cabezas cambiadas en las 74 listas
timsTOF demuestra que el panel es ciego a los **cambios de cabeza** de VT en el instrumento del
test. **No** demuestra que sea ciego a VT: una capa puede mover candidatas en los puestos 2-25
sin tocar ninguna cabeza, y eso entra en el MRR. Me quedo con el enunciado estrecho.

## La tensión, y su álgebra

**Datos a reconciliar.** Las ablaciones de STRAT y VT mueven **las mismas 12 moléculas**; y
quitar VT da **+0.025** en las **357** limpias.

Con *n* = 357 y Δ = +0.025, la suma de los cambios de rango recíproco tiene que ser
**8.925**. De ahí, las moléculas movidas necesarias según el |d| medio:

| |d| medio | Moléculas movidas necesarias |
|---|---|
| 1.00 | 8.9 |
| **0.744** | **12.0** (el escenario extremo) |
| 0.50 | 17.9 |
| 0.30 | 29.8 |
| 0.10 | 89.2 |
| 0.05 | 178.5 |
| 0.02 | 446.2 (imposible, excede *n*) |

Y las cotas por el otro lado: si de verdad **solo** se mueven 12 moléculas, el techo absoluto es
**12/357 = 0.0336**; con |d| ≤ 0.5 el techo baja a **0.0168**, que **ya no alcanza** el +0.025.

## Tres escenarios, y por qué importa cuál es

1. **VT mueve 12-18 moléculas con |d| entre 0.5 y 0.74.** Cabe, pero exige que casi cada
   movimiento sea un primer puesto ganado o perdido. Extremo.
2. **VT mueve del orden de 90 a 180 moléculas con movimientos de cola** (|d| 0.05-0.10). El
   +0.025 se explica sin nada extremo, y entonces el "12" cuenta **solo cabezas**, como propuso
   el hilo del test oculto. Esto además explica el cero de las 74 timsTOF **sin** concluir que
   VT no haga nada allí.
3. **VT mueve pocas moléculas con |d| moderado.** Entonces el +0.025 **no cuadra**, y habría que
   revisar si se midió sobre 607, o sobre 357 con np250 dentro por error.

**El escenario 3 es el que urge descartar**, porque si el +0.025 proviene del panel contaminado,
toda la discusión de hoy sobre VT cambia de base, incluida la conclusión de que la divergencia
es de población.

## Pedido planteado al hilo de experimentos (lectura, minutos)

VT **sola** frente a arm1, desglosado por panel de origen (rypar / ciead / myco / mfsa /
mycoext / np250), con:

- (a) cabezas movidas;
- (b) **moléculas cuya lista cambia aunque no cambie la cabeza**;
- (c) la suma de |d| y el |d| medio;
- (d) **sobre qué población exacta** se midió el +0.025.

Con esos cuatro números la discusión se cierra sin más argumentación.

## Estado de mis hipótesis sobre la inversión de VT

| Hipótesis | Estado |
|---|---|
| Contaminación por np250 | **descartada** (R71: el signo es positivo también sin np250) |
| Mezcla de clases 1/2/3 | **descartada** (ronda 86 del hilo del test oculto: el signo es el mismo en los dos regímenes; residuo de −0.059, 2.5 sd) |
| Instrumento | **sin apoyo**: en las 74 timsTOF no hay cambios de cabeza que medir |
| Población del extracto | **sobreviviente por eliminación**, y con un indicio suave a favor |
