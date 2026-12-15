"""P(medalla) SIN suponer empates: Kaggle ordena por el puntaje completo.
Tablero real de 7.304 equipos; nuestro puesto publico 637; bronce en el 730."""
import numpy as np
rng=np.random.default_rng(0)
BINS=[(0.536,21),(0.535,86),(0.534,52),(0.533,72),(0.532,1035),(0.531,629),
      (0.530,23),(0.529,17),(0.528,10)]
N_ARRIBA=192          # equipos con puntaje > 0,536 (mejor rango de 0,536 = 193)
N_TOTAL=7304
N_COLA=N_TOTAL-N_ARRIBA-sum(n for _,n in BINS)
CORTE=730
NUESTRO_RANGO=637

def publicos():
    xs=[]
    # los de arriba: de 0,5365 a 0,60, decayendo
    xs.append(0.5365+np.abs(rng.normal(0,0.012,N_ARRIBA)))
    for c,n in BINS:
        xs.append(rng.uniform(c-0.0005,c+0.0005,n))
    # cola larga por debajo de 0,5275
    xs.append(0.5275-np.abs(rng.normal(0,0.06,N_COLA)))
    return np.concatenate(xs)

def nuestro_publico(pub):
    """nuestro puntaje tal que exactamente NUESTRO_RANGO-1 equipos nos superan"""
    s=np.sort(pub)[::-1]
    return s[NUESTRO_RANGO-2]-1e-9

def sim(s_comp, dmrr_B=0.0, reps=3000):
    ok_A=0; ok_AB=0
    for _ in range(reps):
        pub=publicos(); yo=nuestro_publico(pub)
        priv=pub+rng.normal(0,s_comp,pub.size)
        # nuestro privado: A, y B que difiere en 19 cabezas (sd de la diferencia 0,0105/sqrt?)
        a=yo+rng.normal(0,s_comp)
        # B comparte 256/275 cabezas con A: su desviacion propia extra tiene sd reducida
        sdB=s_comp*np.sqrt(19/275)
        b=a+dmrr_B+rng.normal(0,sdB*np.sqrt(2))
        if (priv>a).sum()+1<=CORTE: ok_A+=1
        if (priv>max(a,b)).sum()+1<=CORTE: ok_AB+=1
    return ok_A/reps, ok_AB/reps

print(f'tablero {N_TOTAL} equipos, nuestro puesto publico {NUESTRO_RANGO}, bronce en el {CORTE}')
print('Kaggle ordena por el puntaje completo: no hay empate protector\n')
print(f'{"sd privado-publico":>19s} {"solo A":>8s} {"A + B":>8s} {"ganancia":>9s}')
for s in [0.005,0.010,0.015,0.020]:
    a,ab=sim(s)
    print(f'{s:19.3f} {a:8.3f} {ab:8.3f} {ab-a:+9.3f}')
print('\nsi B fuera 0,002 mejor que A en el privado (lo que sugiere el panel):')
for s in [0.010,0.020]:
    a,ab=sim(s,0.002)
    print(f'{s:19.3f} {a:8.3f} {ab:8.3f} {ab-a:+9.3f}')
