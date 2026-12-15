# Ronda 35 — La rama de los mamíferos: conjugados

Fecha: 2026-12-12 (hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Completa el triángulo del anfitrión. Numérico **calculado con RDKit 2026.03.3**, no recordado.

## El hueco

**[dato oficial, pestaña Data]** El test son *"moléculas que se parecen a las que se encuentran en
muestras naturales de **plantas, mamíferos o microbios**"*.

Nuestra investigación ha ido casi toda a **plantas** (rondas 13, 27, 31, 33). La ronda 34 miró los
**microbios** y el hilo de experimentos confirmó que esa vía ya estaba agotada (E-B del 10-dic:
431.528 espectros públicos nuevos, 9 aciertos de cabeza y 7 rotos, no adoptado). Queda la tercera
pata sin mirar: **los mamíferos**.

## Qué es la química de mamífero en MS/MS

**[inferencia con base en el dato de arriba]** Los metabolitos de mamífero que aparecen en extractos
biológicos son en buena parte **conjugados**: el organismo cuelga un grupo polar a una molécula para
excretarla. Los cinco de siempre son sulfato, glucurónido, glicina, taurina y glutatión.

Y eso es **el mismo mecanismo de la ronda 33**: una molécula base más un apéndice que se pierde
limpio en el espectro. Las pérdidas, calculadas:

| Conjugado | Molécula libre | **Pérdida neutra** |
|---|---|---|
| **Sulfato** | H2O4S (97,9674) | **79,9568** |
| **Glucurónido** | C6H10O7 (194,0427) | **176,0321** |
| **Glicina** | C2H5NO2 (75,0320) | **57,0215** |
| **Taurina** | C2H7NO3S (125,0147) | **107,0041** |
| **Cisteína** | C3H7NO2S (121,0197) | **103,0092** |
| **Glutatión** | C10H17N3O6S (307,0838) | **289,0732** |
| Acetilo | C2H4O2 (60,0211) | 42,0106 |
| Metilo | CH4O (32,0262) | 14,0157 |

El glucurónido ya estaba en la tabla de la ronda 33 (los glicósidos vegetales y los glucurónidos de
mamífero comparten exactamente la misma pérdida, 176,0321): **la misma búsqueda sirve para las dos
ramas**.

**Comprobación hecha:** el sulfato (79,9568) **no colisiona** con ninguna suma de uno a cuatro
azúcares (ni a 0,5 Da). Es una pérdida inconfundible: si aparece, es un sulfato.

## Tres consecuencias concretas

**1. El diagnóstico G-1 de la ronda 33 se amplía gratis.** La misma pasada que busca
`precursor − 162,0528` puede buscar a la vez `− 79,9568`, `− 176,0321`, `− 57,0215` y `− 107,0041`.
Es la misma línea de código con cuatro constantes más, y cubre las tres ramas de una vez.

**2. Los conjugados chocan de frente con el problema de las sales (ronda 23).** Un sulfato o un
glucurónido es un **ácido fuerte**, y las bases de datos lo guardan muchísimas veces como
**sal sódica o potásica**. Bajo la métrica oficial eso es **fallo garantizado**: el filtro de
composición de átomos pesados cuenta el Na y rechaza el candidato (confirmado con el código en la
ronda 30; medido con benzoato de sodio y berberina cloruro en la ronda 23).
→ **C-11 (pasar cada candidata por "fragmento mayor" antes de escribir el CSV) vale más de lo que
parecía**, porque pega justo en la rama de mamífero. Y refina C-10: al contar identidades hoy
inalcanzables, **mirar por separado las que llevan sulfato o glucurónido**.

**3. Hay una asimetría de aducto aprovechable.** Los sulfatos y glucurónidos son ácidos: ionizan
mucho mejor en **modo negativo**. Si en el test una molécula aparece solo con `[M-H]-`,
`[M+CH2O2-H]-` o `[M+Cl]-`, es una **pista débil pero gratis** de que lleva un grupo ácido. Lo que
hay que medir: en `enveda-np-examples` y en train, el enriquecimiento de grupos ácidos
(sulfato, glucurónido, carboxilo) entre las moléculas que solo tienen espectros negativos.

## Lo que esto NO dice

- **Que haya conjugados de mamífero en el test es inferencia.** El dato es que el anfitrión nombra
  mamíferos; cuántos hay no se sabe y la distribución de clases está oculta.
- Las pérdidas están calculadas y son exactas, pero **la lista de conjugados no es exhaustiva**
  (faltan N-acetilcisteína, carnitina, fosfatos, y los de fase I).
- **No he medido ningún espectro ni ninguna candidata del pool**: no los tengo en este contenedor.
- Lo del modo negativo es una correlación química bien conocida, pero **no la he medido en estos
  datos**: por eso va como medición, no como hallazgo.
- No se tocó ningún archivo del repositorio ni ninguna submission.

## Script

`/mnt/project-files/investigacion/conjugados_perdidas.py`
