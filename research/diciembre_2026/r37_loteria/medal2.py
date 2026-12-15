"""Modelo B: el bloque de 0.532 son ~1035 equipos con el MISMO notebook publico.
Entonces su puntaje privado es casi identico entre si y el desempate es por antiguedad.
Nuestra plaza depende de cuantos equipos superan al bloque en privado.
Supuestos explicitos; es un modelo, no una prediccion."""
import numpy as np
rng=np.random.default_rng(23)
SD_MOL=0.4418; N=276; SE=SD_MOL/np.sqrt(N)
BRONCE=730
ENCIMA=423          # equipos con mas de 0.532 en publico
NUESTRO_OFFSET=637-424   # 213 posiciones dentro del bloque, por antiguedad
BLOQUE_0531=629     # equipos a 0.531, a 0.001 de nosotros
print("error estandar privado: %.4f"%SE)
print("para bronce hace falta que no mas de %d equipos superen al bloque"%(BRONCE-NUESTRO_OFFSET-1))
CUPO=BRONCE-NUESTRO_OFFSET-1
def sim(delta,rho_0531=0.95,n=20000,p_arriba_cae=0.25):
    ok=0
    for _ in range(n):
        base=rng.normal(0,SE*np.sqrt(rho_0531))     # ruido comun del notebook compartido
        yo=base+rng.normal(0,SE*np.sqrt(1-rho_0531))+delta
        # los 629 de 0.531: misma base, menos 0.001 de habilidad real
        o531=base+rng.normal(0,SE*np.sqrt(1-rho_0531),BLOQUE_0531)-0.001
        # los 423 de arriba: habilidad real mayor; una fraccion puede caer por debajo
        sup=rng.normal(0.004,SE*0.5,ENCIMA)+base*0.0
        n_superan=int((o531>yo).sum()+(sup>yo).sum())
        if n_superan<=CUPO: ok+=1
    return ok/n
print()
print("%-10s %s"%("mejora","P(bronce) en el modelo B"))
for d in (0.0,0.002,0.005,0.010,0.015,0.020,0.030):
    print("%-10.3f %.1f%%"%(d,100*sim(d)))
