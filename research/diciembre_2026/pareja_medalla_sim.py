"""Misma maquinaria: P(medalla) de A+B frente a B+B', segun cuanto de la ventaja
del panel para B (+0,008) se traslade al privado."""
import numpy as np
rng=np.random.default_rng(1)
BINS=[(0.536,21),(0.535,86),(0.534,52),(0.533,72),(0.532,1035),(0.531,629),(0.530,23),(0.529,17),(0.528,10)]
N_ARRIBA=192; N_TOTAL=7304; N_COLA=N_TOTAL-N_ARRIBA-sum(n for _,n in BINS); CORTE=730; RANGO=637
def publicos():
    xs=[0.5365+np.abs(rng.normal(0,0.012,N_ARRIBA))]
    for c,n in BINS: xs.append(rng.uniform(c-0.0005,c+0.0005,n))
    xs.append(0.5275-np.abs(rng.normal(0,0.06,N_COLA)))
    return np.concatenate(xs)
def sim(s, vent, reps=3000):
    """vent = ventaja real de B en el privado"""
    okAB=0; okBB=0
    sdK=s*np.sqrt(19/275)*np.sqrt(2)
    for _ in range(reps):
        pub=publicos(); srt=np.sort(pub)[::-1]; yo=srt[RANGO-2]-1e-9
        priv=pub+rng.normal(0,s,pub.size)
        a=yo+rng.normal(0,s)
        b=a+vent+rng.normal(0,sdK)
        bp=a+vent+rng.normal(0,sdK)
        if (priv>max(a,b)).sum()+1<=CORTE: okAB+=1
        if (priv>max(b,bp)).sum()+1<=CORTE: okBB+=1
    return okAB/reps, okBB/reps
print('sd privado-publico 0,010; nuestro puesto 637 de 7.304, bronce en el 730')
print(f'{"ventaja real de B":>18s} {"A + B":>8s} {"B + B\'":>8s} {"dif":>8s}')
for v in [-0.004,-0.002,0.000,0.002,0.004]:
    ab,bb=sim(0.010,v)
    print(f'{v:18.3f} {ab:8.3f} {bb:8.3f} {bb-ab:+8.3f}')
