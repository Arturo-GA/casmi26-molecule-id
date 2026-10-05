# Lo que enseña la investigación hecha sobre NIST (corte: 4-oct-2026)

Complemento de los documentos de `docs/`. Aquellos cubren el foro, los notebooks
públicos, la literatura de modelos y las arquitecturas a probar. Esta carpeta cubre lo
que faltaba: **la literatura construida sobre las librerías de NIST** (cómo busca NIST,
cómo construye y limpia sus espectros, qué se midió sobre NIST 11/17/20/23 y cómo
preprocesan los m/z los modelos entrenados con ellas) y **el código con que Enveda
generó `enveda-180`**, la librería del mismo instrumento que el test.

Aquí no hay datos de NIST ni de ninguna librería comercial: solo reglas, parámetros y
resultados publicados.

> **NIST está prohibido.** El host lo dijo sin matices: cualquier solución que use
> NIST o un modelo entrenado con NIST queda descalificada. De un trabajo sobre NIST se
> copia el método, nunca los pesos ni los datos. Qué es método y qué es artefacto,
> trabajo por trabajo, está en [09-modelos-y-licencias.md](09-modelos-y-licencias.md).

## Qué leer y dónde

| Para… | En esta carpeta | En `docs/` |
|---|---|---|
| saber qué probar primero | [REGLAS.md](REGLAS.md): experimentos N01–N16 | [`BACKLOG.md`](../BACKLOG.md): E00–E61 |
| el estado del LB y de los notebooks | [01](01-estado-competencia.md): cortes de medalla, la receta v29 y su réplica | [`FORUM.md`](../FORUM.md), [`PUBLIC_PIPELINES.md`](../PUBLIC_PIPELINES.md) |
| entender los espectros | [02](02-conocer-los-datos.md): código de Enveda-180, cada librería, cómo construye NIST la suya | `FORUM.md` §4 |
| limpiar la lista m/z – intensidad | [03](03-preprocesamiento-espectros.md): piso, ruido, precursor, tolerancias, pesos, vocabulario de fórmulas | [`PAPERS.md`](../PAPERS.md) §2, [`ARCHITECTURES.md`](../ARCHITECTURES.md) §3.2 |
| librería y análogos | [04](04-busqueda-y-analogos.md): búsqueda de identidad, en fuente e híbrida de NIST; subestructura común de la lista | `ARCHITECTURES.md` §3.3, `PAPERS.md` §6 |
| masa, aductos y fórmula | [05](05-masa-aductos-formula.md): tabla de aductos, Siete Reglas de Oro, subfórmulas | `PAPERS.md` §3 |
| separar isómeros | [06](06-fragmentacion-e-isomeros.md): reglas de fragmentación, pérdidas neutras, fórmula de MetFrag | `PAPERS.md` §5, `ARCHITECTURES.md` §3.5–3.6 |
| ordenar la lista final | [07](07-ranking-priors-fusion.md): de dónde sale el prior de popularidad, forma de la métrica | [`PAST_COMPETITIONS.md`](../PAST_COMPETITIONS.md), `ARCHITECTURES.md` §1.1 |
| validar | [08](08-validacion.md): cifras de fuga, cómo evalúa NIST una búsqueda de análogos | [`VALIDATION.md`](../VALIDATION.md) |
| qué se puede usar | [09](09-modelos-y-licencias.md): idea frente a artefacto en cada trabajo sobre NIST | [`RESOURCES.md`](../RESOURCES.md) |
| fuentes | [BIBLIOGRAFIA.md](BIBLIOGRAFIA.md) | `PAPERS.md` |
| constantes | [tablas/](tablas/): aductos, pérdidas neutras, ΔM entre análogos, iones diagnóstico | |

Donde las dos fuentes tratan lo mismo, manda `docs/`; aquí se enlaza en vez de repetir.

## Cómo está marcada la evidencia

- **[paper]** publicado; **[código]** leído en un repositorio público.
- **[LB]** medido en el leaderboard público por otro equipo; **[foro]** medido por otro
  participante en su validación.
- **[lectura]** inferencia nuestra: una hipótesis que hay que medir.
- **[general]** conocimiento estándar de espectrometría, no verificado en esta revisión.

Ningún número es nuestro. Los resultados medidos sobre NIST son, además, un techo
optimista: sus espectros son consensos anotados y revisados a mano, y los nuestros no.

## Lo que NIST aporta a la arquitectura

1. **El canal de análogos es la búsqueda híbrida de NIST a medio hacer.** El original
   empareja pico a pico, reparte la abundancia cuando un pico coincide directo y
   desplazado, no limita ΔM y rinde mejor a baja energía. Con eso, el 85 % de los hits
   es de la clase correcta. ([04](04-busqueda-y-analogos.md))
2. **La lista de análogos se lee como un esqueleto común más una diferencia de masa.**
   NIST extrae la subestructura común de los mejores m de n hits y busca en una tabla
   el ΔM que le falta. Es justo el caso que la propagación por Tanimoto resuelve mal:
   la respuesta es un derivado, no un duplicado de un análogo.
3. **Un tercio de la librería de NIST son espectros de fragmentos en fuente.** Tres de
   los diez aductos del test lo son, y los modelos entrenados con `[M+H]+` fallan en
   ellos. Hay que tratarlos como consultas con reglas propias.
4. **Los espectros del test son sumas de cuentas crudas.** El código de Enveda no hace
   consenso ni anota picos; con `base_peak_intensity` se recuperan las cuentas y un
   piso absoluto separa ruido de señal mejor que uno relativo.
   ([02](02-conocer-los-datos.md), [03](03-preprocesamiento-espectros.md))
5. **10 000 fórmulas explican el 98 % de la señal.** Lo midió Enveda sobre NIST-20. El
   vocabulario se puede reconstruir desde train y sirve para tokenizar, comparar y
   filtrar picos sin depender de la tolerancia en m/z.
6. **Los pesos por m/z no sirven en MS/MS**, y realzar los picos pequeños perjudica
   justo en los glicósidos. Es la conclusión del paper de pesos del propio host.
7. **Una pérdida neutra prueba presencia, no ausencia**: 99 % de especificidad y 35–86 %
   de sensibilidad. Y hace falta tolerancia de centésimas: hexosa y cafeoilo difieren
   en 0.021 Da. ([06](06-fragmentacion-e-isomeros.md))
8. **El buscador de NIST rebaja la nota con menos de cuatro picos** y compara solo en el
   rango de m/z que ambos espectros cubren. Dos reglas baratas.
9. **Hay un desfase de ~0.5 mDa en modo positivo** y su origen está en una constante
   del código de calibración de Enveda. Importa para todo lo que asigne fórmulas a
   picos.
10. **El prior de popularidad tiene más de una década de respaldo en CASMI**, pero solo para
    compuestos conocidos; aquí vale entre +0.002 y +0.014 según quién lo mida.
    ([07](07-ranking-priors-fusion.md))

## Regenerar las tablas

```bash
python tools/build_research_tables.py
```

Las masas se calculan desde la fórmula; no hay ningún valor escrito a mano.
