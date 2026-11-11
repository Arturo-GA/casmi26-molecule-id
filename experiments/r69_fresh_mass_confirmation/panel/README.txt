R69: panel ciego para confirmar la corrección de masa

Estado: preparación y auditoría terminadas; falta la comprobación de las máscaras
en todos los canales de ejecución. No se han calculado predicciones de R69.

40 identidades y 40 esqueletos, con 137 espectros públicos timsTOF de
enveda-np-examples. Cada consulta tiene al menos tres energías individuales en eV,
aducto [M+H]+ positivo y al menos cinco fragmentos válidos por observación.
Se conservaron todas las observaciones que cumplieron los criterios.

La selección se fijó mediante el hash R69_20261106 antes de las predicciones.
De 99 identidades elegibles (86 esqueletos), las exclusiones dejaron 72 identidades
y 66 esqueletos. Se excluyeron todas las identidades y esqueletos R67/R68 y los
312 grupos de la máscara agregada R61/R49 previamente observada. La selección no
usó el éxito de la reparación, familia química, carboxilos ni rareza elemental.
No se pudo auditar toda la historia del proyecto mediante listas públicas seguras:
no afirmar independencia frente a todos los experimentos antiguos.

24 identidades se retiran globalmente de bibliotecas, catálogos, cachés y semillas;
16 consultas mantienen intactas sus referencias como controles. La pertenencia
de cada consulta, sus respuestas y su correspondencia con la fuente permanecen
exclusivamente bajo curator_private. El analista y los notebooks no reciben esa
tabla. La máscara contiene una unión sin correspondencia consulta-respuesta.
La generación legítima con trazabilidad puede proponer una identidad retirada;
la máscara solo impide recuperarla o usarla como semilla.

Archivos autorizados para copiar al paquete privado de Kaggle:
  queries.parquet
  sample.csv
  safe_manifest.json
  PROTOCOL.txt
  curator_private/mask_payload/reference_mask.json
  curator_private/mask_payload/reference_identity_lookup.parquet
Los dos últimos se copian por ruta y hash sin mostrar sus valores. Ningún otro
archivo de curator_private debe distribuirse. PREPARATION_AUDIT.json y
PANEL_FREEZE.json contienen solo comprobaciones agregadas y hashes; pueden
conservarse como recibos de preparación junto al paquete si el productor lo requiere.

PREPARATION_AUDIT.json confirma el esquema público exacto, las 137 observaciones
contra todos sus campos originales, selección/asignación por hash, 40 esqueletos,
cero solapamiento de identidad/esqueleto R67/R68 y cero grupos R61/R49. La máscara
abarca 24 grupos y 27 estructuras de origen, sin bloquear ningún control.

Limitación esencial: las 40 moléculas están en train y MassSpecGym; los pesos,
rankers y umbrales públicos tienen exposición previa. Esto prueba un mecanismo
de recuperación con estructuras retiradas, no clase 3 real sin exposición ni una
mejora del leaderboard. No retirar el prior documental ni cambiar los pesos.

El siguiente paso necesita Engine2 nuevo para estas 40 consultas y esta máscara;
no reutilizar el caché de 20 de R68. Después, ambos brazos consumen el mismo
resultado nuevo congelado. La ejecución completa tiene que auditar nuevamente
todos los canales y el linaje de las propuestas antes de permitir la evaluación.
Recursos previstos por el protocolo general: Engine2 2–3 horas; comparación
completa 5–8 horas de GPU. Esta preparación solo usó CPU de un hilo, sin GPU.
Solo evaluar una vez, tras congelar y autorizar explícitamente ambos brazos.
