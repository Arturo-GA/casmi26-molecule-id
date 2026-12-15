# CASMI 2026 — identificación de moléculas a partir de espectros de masas

**Traspaso del 11 de noviembre de 2026.** Empezar por el [estado verificado y las instrucciones de Arturo](docs/TRASPASO_20261111.md). R78 quedó cerrado. Los modelos propios anteriores y el generador R77 quedan retirados de las futuras pruebas. Las hipótesis evaluadas y los motivos de descarte se pueden consultar en el [historial de experimentos](docs/HISTORIAL_EXPERIMENTOS.md).

Solución para la competencia de Kaggle [Enveda CASMI 2026 — Molecule ID From Mass
Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
dado el espectro MS/MS de una molécula desconocida, predecir hasta 25 estructuras
candidatas (SMILES) ordenadas de mejor a peor. Métrica: **MRR@25** sobre el
InChIKey14 (conectividad 2D, sin estereoquímica).

**Estado al cierre del 5-oct-2026 (Perú): experimentos pausados por Arturo.** El
baseline V29 propio, que usa GPU de Kaggle, obtuvo **0.397**; el reordenamiento
E9 obtuvo el mismo puntaje mostrado. E11 fue enviado y sigue pendiente en la
instantánea de cierre. La GPU local permanece reservada para RSNA.

- [Cierre y evidencia E1–E11](docs/CIERRE_20261005.md).
- [Roadmap para una solución robusta](docs/ROADMAP_ROBUSTO.md).
- [Estado operativo y cronología](experiments/STATUS.txt).

La descripción siguiente corresponde al **pipeline CPU original (0.230)**.
El pipeline V29 actual y sus fuentes están en `submissions/baseline_audit_e10/`
y `submissions/v29_e9/`. No ejecutar coordinadores históricos ni enviar nuevas
versiones mientras siga la pausa.

## Idea

La métrica premia *ordenar* moléculas reales, no *generar* SMILES: un hidroxilo mal
puesto en una molécula de 350 Da vale cero. Por eso el pipeline es de recuperación:

1. **Ventana de masa.** Del m/z del precursor y el aducto se deriva la masa neutra
   monoisotópica; se toman como candidatas todas las estructuras del pool
   (estructuras de `train` + COCONUT) dentro de ±10 ppm. Mediana: decenas de
   candidatos.
2. **Búsqueda espectral con desplazamiento de masa.** Se compara el espectro de
   consulta contra la librería de referencia permitiendo un desplazamiento de masa
   (±200 Da). Dos moléculas con el mismo esqueleto y un sustituyente distinto
   fragmentan casi igual, con los picos corridos por la diferencia de masa: así se
   encuentran *análogos* de moléculas que no están en ninguna librería.
3. **Propagación.** `score(c) = max_a sim(a)^p · Tanimoto(fp_c, fp_a)`: la
   estructura conocida del análogo se "propaga" a los candidatos parecidos.
   Si la molécula sí está en la librería, aparece como análogo con desplazamiento 0
   y Tanimoto 1.0, de modo que el mismo mecanismo resuelve los casos fáciles.
4. **Anclaje.** Un hit directo con similitud ≥ 0.60 se coloca primero.

Ver [docs/COMPETITION.md](docs/COMPETITION.md) para las reglas y el formato de datos,
[docs/RESEARCH.md](docs/RESEARCH.md) para lo que se aprendió de los notebooks
públicos y la literatura, y [docs/IDEAS.md](docs/IDEAS.md) para lo que falta probar y
[docs/STRATEGY.md](docs/STRATEGY.md) para el plan con el que se intenta superar al top.

Investigación del 4-oct-2026 (foro completo, notebooks públicos, literatura y
competencias previas), pensada para decidir qué arquitecturas probar:

- [docs/ARCHITECTURES.md](docs/ARCHITECTURES.md): principios de diseño con su evidencia
  y cuatro arquitecturas para probar. Empezar por aquí.
- [docs/BACKLOG.md](docs/BACKLOG.md): experimentos concretos, con criterio para aceptar
  cada uno, y lo que ya está descartado con evidencia.
- [docs/VALIDATION.md](docs/VALIDATION.md): cómo medir sin engañarse (paneles, fugas,
  ruido).
- [docs/PUBLIC_PIPELINES.md](docs/PUBLIC_PIPELINES.md): qué hacen los notebooks públicos
  (0.335 → 0.405) y cuánto vale cada pieza.
- [docs/FORUM.md](docs/FORUM.md): mediciones, defectos de los datos y reglas aclaradas
  por el anfitrión.
- [docs/PAPERS.md](docs/PAPERS.md): unos 45 trabajos por etapa del pipeline, con
  arquitectura, cifras, ablaciones y límites.
- [docs/PAST_COMPETITIONS.md](docs/PAST_COMPETITIONS.md): CASMI anteriores y competencias
  de Kaggle con estructura parecida.
- [docs/RESOURCES.md](docs/RESOURCES.md): datos, pesos y herramientas externas, con su
  elegibilidad y cifras de cómputo.

## Estructura

```
kaggle/casmi26_retrieval.py    pipeline completo (se sube como script kernel)
kaggle/kernel-metadata.json    metadatos del kernel (CPU, sin internet, datasets adjuntos)
tests/test_kernels.py          pruebas de los núcleos numba, sin datos de la competencia
tools/                         scripts para subir el kernel y enviar el submission
docs/                          contexto de la competencia, investigación, ideas, bitácora
experiments/                   una carpeta por envío: config, métricas y notas
```

## Uso

```bash
# pruebas locales (no requieren los datos de la competencia)
python tests/test_kernels.py

# subir el kernel a Kaggle y ejecutarlo
bash tools/push_kernel.sh

# ver el estado y los logs de la última ejecución
bash tools/kernel_status.sh
```

Requiere la CLI de Kaggle autenticada y haber aceptado las reglas de la competencia.

## Datasets externos usados

Permitidos por las reglas (datos públicos y gratuitos), adjuntos al kernel porque no
hay internet en tiempo de ejecución:

| Dataset | Para qué |
|---|---|
| `aidensong123/casmi26-coconut-202609` | COCONUT 2.0: ~739k productos naturales; amplía el pool de candidatos a moléculas sin espectro de referencia |
| `aidensong123/casmi26-offline-rdkit-2026033` | wheel de RDKit 2026.03.3 (la versión que usa el scorer) |

## Estado

Ver [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) para la bitácora de envíos y sus
puntajes.
