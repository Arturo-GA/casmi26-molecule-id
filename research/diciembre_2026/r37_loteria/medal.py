"""Probabilidad de medalla desde dentro del bloque empatado, por simulacion.
Supuestos explicitos arriba; es un modelo, no una prediccion."""
import numpy as np
rng=np.random.default_rng(11)
SD_MOL=0.4418          # desviacion por molecula del modelo de lot.py
N_PRIV=276             # moleculas privadas
SE=SD_MOL/np.sqrt(N_PRIV)
BLOQUE=1035            # equipos con 0.532 publico
POR_ENCIMA=423         # equipos con mas de 0.532 publico (rangos 1-423)
BRONCE=730             # rango de corte de bronce
CUPO=BRONCE-POR_ENCIMA # plazas de bronce dentro del bloque
print("plazas de medalla dentro del bloque: %d de %d (%.1f%%)"%(CUPO,BLOQUE,100*CUPO/BLOQUE))
print("error estandar privado por equipo: %.4f"%SE)
print()
def sim(delta, rho, n=20000):
    gan=0
    for _ in range(n):
        # ruido comun (mismas moleculas privadas para todos) + ruido propio
        comun=rng.normal(0,SE*np.sqrt(rho))
        otros=comun+rng.normal(0,SE*np.sqrt(1-rho),BLOQUE-1)
        yo=comun+rng.normal(0,SE*np.sqrt(1-rho))+delta
        if (otros>yo).sum()<CUPO: gan+=1
    return gan/n
print("%-10s %-8s %s"%("mejora","rho","P(medalla desde el bloque)"))
for delta in (0.0,0.002,0.005,0.010,0.015,0.020,0.030):
    for rho in (0.8,0.95):
        print("%-10.3f %-8.2f %.1f%%"%(delta,rho,100*sim(delta,rho)))
