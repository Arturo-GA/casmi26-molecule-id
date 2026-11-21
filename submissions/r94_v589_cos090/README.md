# Candidata de CASMI 2026 · V589 con coseno externo de 0,90

El [paquete descargable](casmi26-r94-v589-cos090.zip) contiene el [notebook](kaggle/casmi26-r94-v589-cos090.ipynb) y la [configuración privada para una T4](kaggle/kernel-metadata.json). Los mismos archivos están descomprimidos en la carpeta [kaggle](kaggle). Kaggle vuelve a ejecutar el notebook con los espectros ocultos y recoge `/kaggle/working/submission.csv`. La ejecución visible de V589 usa 400 filas de ejemplo para comprobar el formato.

La única modificación del cálculo es elevar de 0,80 a 0,90 el coseno mínimo para que una referencia externa pase al primer puesto. Se requieren al menos cuatro picos coincidentes. Cuando la biblioteca interna ya alcanza 0,90, V589 conserva su orden. Las dos bibliotecas externas son la de Takumu Hata y MassBank armonizada. [Notebook original de guhongbin, versión 1](https://www.kaggle.com/code/guhongbin/casmi26-v589-alex0484-extlib)

## Verificación en 136 moléculas reservadas

| Medida | V589 original | Candidata |
| --- | ---: | ---: |
| MRR@25 | 0,64142 | 0,65613 |
| Molécula correcta en primer puesto | 79 | 83 |
| Molécula correcta entre las 25 primeras | 102 | 102 |

La diferencia emparejada fue **+0,01471** con IC del 95 % de **+0,00368 a +0,02941**. La candidata conservó cuatro líderes que el umbral original desplazaba al segundo puesto. Los cuatro eran de RIKEN. Ninguna de las 24 moléculas de Enveda activó la regla. Con la biblioteca restringida a mediciones independientes, la diferencia fue +0,00735 con IC del 95 % de 0,00000 a +0,01838. [Resultados de R94](../../experiments/r94_external_promotions/RESULTS.txt)

La prueba local ejecuta la función incluida en el notebook con las dos bibliotecas completas y las listas y confianzas producidas por la versión 1 del ensayo privado. Comprueba cada lista de SMILES y cada puesto con RDKit 2026.03.3. También comprueba el orden de los 400 identificadores del ejemplo y la selección del modo de cálculo completo cuando Kaggle presenta el test oculto. La puntuación de la competencia queda pendiente. [Verificación del paquete](verification.json) · [Ejecución de V589 sobre la reserva](https://www.kaggle.com/code/jarturo/casmi26-r94-v589-external-promotion)

## Procedencia del entrenamiento de V589

El motor de ranking ejecutado en R94 recibió los dos archivos siguientes a través de `casmi26-attributed-v4g-reproduction-assets`. El organizador aclaró el 11 de noviembre que la falta de código necesario para reproducir una solución puede dar lugar a descalificación. [Aclaración del organizador](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/753662#3553097) · [Consulta que identifica estos dos archivos](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/754292#3550245)

- **`rank_train.npz` de prvsiyan.** El autor recuperó el programa `make_ranker3.py` para generar las filas. Su documentación identifica dos entradas intermedias cuyos programas de origen siguen pendientes de confirmar. [Ficha del dataset](https://www.kaggle.com/datasets/prvsiyan/casmi26-ranker-features/versions/6) · [Código recuperado y dependencias documentadas](https://github.com/cubres/enveda-casmi-2026/blob/f4b645acffa70809885eb14082fbe83af47a903d/reproduction/legacy-v2/ranker_lineage/README.txt)
- **`sim_rank_rows_nofp.npz` de megayak.** La versión 4 publica las filas y describe su simulación. En los archivos publicados y los notebooks revisados se pudo comprobar el uso de esas filas. Sigue pendiente localizar el programa que las generó. [Ficha del dataset](https://www.kaggle.com/datasets/megayak/casmi26-simulated-ranker-rows/versions/4) · [Notebook del autor](https://www.kaggle.com/code/megayak/casmi26-two-rankers-one-engine)

Para recomendar un envío oficial quedan por verificar esos pasos de generación. Sustituir los archivos por filas generadas con código y datos de origen conocidos exigiría volver a medir la variante, porque modificaría el ranking de partida.

## Repetir desde la raíz del proyecto

Con el entorno local del proyecto y las descargas de R80 y R94 presentes, estos comandos reconstruyen el notebook y repiten las pruebas.

```powershell
.\.venv\Scripts\python.exe submissions/r94_v589_cos090/build.py
.\.venv\Scripts\python.exe submissions/r94_v589_cos090/verify.py
```
