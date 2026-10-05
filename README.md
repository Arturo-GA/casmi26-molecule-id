# CASMI 2026 — identificación de moléculas a partir de espectros de masas

Solución para la competencia de Kaggle [Enveda CASMI 2026 — Molecule ID From Mass
Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
dado el espectro MS/MS de una molécula desconocida, predecir hasta 25 estructuras
candidatas (SMILES) ordenadas de mejor a peor. Métrica: **MRR@25** sobre el
InChIKey14 (conectividad 2D, sin estereoquímica).

**Todo el pipeline corre en CPU** (4 vCPU de Kaggle, sin GPU), dentro del límite de
9 horas y sin acceso a internet.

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
- [docs/research/](docs/research/README.md): complemento centrado en la literatura
  sobre las librerías de NIST y el código público de Enveda, con reglas por etapa del
  pipeline, tablas de masas y sus propios experimentos (N01–N16) en
  [docs/research/REGLAS.md](docs/research/REGLAS.md).

## Estructura

```
kaggle/casmi26_retrieval.py    pipeline completo (se sube como script kernel)
kaggle/kernel-metadata.json    metadatos del kernel (CPU, sin internet, datasets adjuntos)
tests/test_kernels.py          pruebas de los núcleos numba, sin datos de la competencia
tools/                         scripts para subir el kernel y enviar el submission
docs/                          contexto de la competencia, investigación, ideas, bitácora
docs/research/                 reglas por etapa del pipeline, licencias, bibliografía y tablas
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
