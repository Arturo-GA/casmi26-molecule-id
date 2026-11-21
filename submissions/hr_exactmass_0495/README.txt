HR EXACT-MASS 0495 — base publica 0.495 + scorer de masa exacta en el ensamble neuronal
Claude, 2026-11-21. Pedido de Arturo: "Si, construyelo" (version de produccion del modelo de masa exacta
integrada en la base 0.495). Protocolo y resultados: experiments/exactmass_prod_20261121/.

QUE ES
Copia privada del notebook publico taeyangg4/casmi26-lb-0-495-network-fr-p5-tail (sha256 en
BASE_SHA256.txt) con tres cambios que build.py aplica y comprueba por asercion:
  1. COMMIT_MODE 'fast' -> 'smoke': el commit ejecuta 12 moleculas visibles por todas las etapas; el rerun
     de puntuacion sobre el test oculto ejecuta todo en cualquier modo.
  2. Celda nueva (hr_cell.py): escribe hr_model.py y hr_stage.py (fuentes propias, con sha256) y define
     hr_member().
  3. Una linea en la celda de ejecucion, despues del ensamble de la base
     (neural_score = 0.5 z(publico) + 0.5 z(V80)): HR_INFO = hr_member().
hr_member() puntua las mismas candidatas con el modelo de bins y deja
     neural_score = media ponderada de z(publico), z(V80) y z(HR)      (pesos en NEURAL_WEIGHTS)
Todo lo que viene despues (consenso leader-safe, fragment check, capa final, regla de masa, red de
vecinos, biblioteca externa, FR 3-25, cola P5) queda igual y consume ese puntaje. Si la etapa falla o los
pesos no estan adjuntos, el notebook sigue con el ensamble de la base. Con peso 0 reproduce la base.

ARCHIVOS
  build.py        genera kernel/<slug>.ipynb y kernel/kernel-metadata.json (el .ipynb no se versiona)
  hr_cell.py      la celda nueva (los marcadores __HR_SOURCES__ / __HR_SHA256__ los rellena build.py)
  test_local.py   prueba local de la celda con las exportaciones de R10 (tuberia publica real, 512 moleculas)
  BASE_SHA256.txt sha256 del notebook publico usado como base
Pesos del modelo: dataset privado jarturo/casmi26-hr-exactmass (datasets/casmi26-hr-exactmass/).

PROCEDENCIA
El modelo HR se entrena solo con el train.parquet oficial. Sin NIST y sin espectros externos. La base
publica si usa bibliotecas externas (MassBank armonizado, GNPS) y modelos de terceros; su procedencia es la
que declaran sus autores y conviene revisarla antes de elegir envios finales (aclaracion del organizador
del 11-nov).

NO HECHO AQUI
Ningun envio a la competencia. Para enviar: una version COMPLETE del notebook, `kg.ps1 limits`, validar
el CSV, anotar el intento en un ledger de esta carpeta y en experiments/STATUS.txt, y un pedido explicito.
