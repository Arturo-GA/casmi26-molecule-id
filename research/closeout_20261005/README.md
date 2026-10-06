# Instantánea pública para el cierre, 6-oct-2026 UTC / 5-oct Perú

No se ejecutaron estos notebooks ni se hicieron submissions durante esta revisión.

- `public_notebooks.csv`: salida de `kaggle kernels list --competition
  enveda-CASMI26-molecule-id-mass-spectra --sort-by scoreDescending --page-size 20 --csv`.
  La API devuelve título, fecha y votos, no el score numérico; ni el título ni
  la posición de la lista certifican calidad, reproducibilidad o medalla.
- `wangpenghua/`, `gengsr/`, `v4n420/`: notebook y metadata descargados mediante
  `kaggle kernels pull ... -m`. `source.txt` extrae solo celdas de código, sin ejecutarlas.
- `static_review.json`: hashes del código extraído y selección de parámetros.
  La búsqueda de IDs literales es una comprobación limitada; no demuestra ausencia
  de mecanismos indirectos ni audita todas las dependencias.

Fuentes:

- https://www.kaggle.com/code/wangpenghua/casmi26-v29-fusion-pop-glmh
- https://www.kaggle.com/code/gengsr/casmi26-fusion-glacier-mh-lb-0-413
- https://www.kaggle.com/code/huseyinemreaksoy/casmi26-v4n-fusion-pubchem-on-public-0-420

V29 usa POOLPOP_MU=0.15. Gengsr declara POP_MU=0.25, FRAG_LAM=0.5,
FRAG_MODE='gap', ICE_LAM_LIB=GL_LAM_LIB=0. El V4n descargado añade, entre
otros cambios, PC_JOIN_N=50 y PC_JOIN_MAX_LIB=0.7. Son candidatos para
ablaciones futuras, no parámetros aprobados para mejorar nuestro control.

Las auditorías históricas siguen en `../top_solutions/` y `../b416/`; no se
sobrescriben con estas descargas. Las licencias y autorías de terceros se
conservan en notebooks/metadatos; el archivo no supone relicenciar el material.
Reglas y discusión: se intentó refrescar la página oficial y el hilo 743254 por
web; no devolvieron texto útil. El análisis de discusión usa `docs/FORUM.md`
con corte explícito de 4-oct, sin presentar ese resumen como lectura actual completa.
