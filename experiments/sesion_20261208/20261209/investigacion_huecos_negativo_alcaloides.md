# Investigación dirigida: modo negativo y alcaloides (2026-12-09)

Búsqueda hecha por un agente con este enfoque: fuentes poco conocidas, solo métodos implementables offline en 4 días, nada de CCS ni movilidad (el test no los trae). [NV] = no verificado sobre el texto completo.

1. **Puntuación taxonómica** (Rutz et al. 2019, Front. Plant Sci., https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2019.01329/full)
   - Método: se suma la mejor puntuación taxonómica del candidato (familia, género y especie) a la puntuación espectral reescalada.
   - Resultado: top-1 de ISDB-DNP sube de 214 a 1510/2107; el de Sirius, de 975 a 1508.
   - Adaptación sin organismo: un prior de número de organismos de LOTUS y de pertenencia a familias vegetales.
2. **Ácidos clorogénicos en [M-H]- 353** [NV parcial]
   - 191 como pico base y casi nada más: 5-CQA. 179 abundante: 3-CQA. 173 como pico base: 4-CQA.
3. **Flavonoles glicosilados** [NV]
   - Si [Y0-H]•- es intenso, apunta a 3-O-glicósido; si domina [Y0-H]-, a 7-O.
   - El cociente radical/aglicona sirve para separar 3-O de 7-O.
4. **Pérdidas neutras en negativo**
   - −162 hexosa, −146 desoxihexosa, −132 pentosa, −176 glucurónido, −44 CO2, −80 SO3.
   - Se usaría como feature de coherencia entre las pérdidas y los grupos del candidato.
5. **Flavonoides en [M-H]-** (Molecules 2024, 29, 5246)
   - Pérdidas dominantes: H2O y luego CO. Una pérdida de más de 100 indica RDA.
   - CH3• aparece en metoxilados. CH4 solo en ramnetina e isoramnetina.
6. **Isoquinolinas** (Sci Rep 2019) [NV]
   - La pérdida de NH3 (17,0265), CH3NH2 (31,0422) o NH(CH3)2 (45,0578) indica cómo está sustituido el nitrógeno.
   - Se puntúa de forma asimétrica: no se castiga si falta la pérdida.
7. **Iones diagnósticos de alcaloides indólicos monoterpénicos y tropánicos** (Plants 2025, PMC12298960; JoVE 66620) [NV]
   - Tropánicos: m/z 156 y 138 en los trisustituidos; pérdida de 100 en los ésteres de tigloílo.
8. **MSnLib** (Zenodo 11163380)
   - Unos 17 700 compuestos con espectros negativos (Orbitrap MSn), sin NIST.
   - Uso: clasificador de subestructuras a partir de pérdidas en [M-H]-.

Contexto local: el 16 % de los ejemplos Enveda solo tiene [M-H]-, y ninguna capa actual los mejora. Los alcaloides son el 24 % de Enveda, frente al 7 % de los paneles.
