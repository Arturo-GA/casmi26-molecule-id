"""Loteria del bloque empatado: si 0.532 publico agrupa ~1035 equipos y el corte de
bronce cae dentro de ese bloque, la medalla la decide el reparto privado.
Modelo explicito y sensibilidad; no es una prediccion."""
import numpy as np
rng=np.random.default_rng(7)

# distribucion por molecula de 1/rank compatible con MRR medio ~0.532
# puestos observables: 1, 2, 3, 4, 5-10, 11-25, fuera
ranks=np.array([1,2,3,4,7,17,0],dtype=float)
# probabilidades ajustadas para dar media ~0.532
p=np.array([0.44,0.09,0.05,0.035,0.08,0.075,0.23])
p=p/p.sum()
val=np.where(ranks>0,1.0/np.maximum(ranks,1),0.0)
mu=float((p*val).sum()); sd=float(np.sqrt((p*(val-mu)**2).sum()))
print("modelo por molecula: media %.4f  desviacion %.4f"%(mu,sd))
for n in (130,276,400):
    print("  error estandar de la media con %3d moleculas: %.4f"%(n,sd/np.sqrt(n)))
print()
# dos equipos con el MISMO puntaje publico: cuanto se separan en privado
for rho in (0.0,0.5,0.8,0.95):
    se=sd/np.sqrt(276)
    d=se*np.sqrt(2*(1-rho))
    print("correlacion entre sus listas rho=%.2f -> desviacion de la diferencia privada %.4f"%(rho,d))
print()
# cuanto hay que mejorar para salir del bloque con probabilidad alta
se=sd/np.sqrt(276)
for delta in (0.002,0.005,0.010,0.020,0.030):
    # probabilidad de que una mejora real delta se vea en privado frente a un rival identico salvo esa mejora
    # rho alto porque son la misma base: usamos rho=0.95
    d=se*np.sqrt(2*0.05)
    from math import erf, sqrt
    pr=0.5*(1+erf(delta/(d*sqrt(2))))
    print("mejora real de %.3f -> probabilidad de quedar por delante en privado: %.1f%%"%(delta,100*pr))
