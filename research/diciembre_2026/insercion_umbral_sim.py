"""Version corregida: la candidata que estaba en el puesto 25 NO baja al 26, se CAE de la lista."""
P1 = 0.40; masa_cola = 0.22
pesos = {q: 1.0/(q**1.1) for q in range(2,26)}
s = sum(pesos.values()); cola = {q: masa_cola*w/s for q,w in pesos.items()}
def perdida(p):
    tot = 0.0
    for q,pr in cola.items():
        if q < p: continue
        tot += pr*(1.0/25 if q == 25 else (1.0/q - 1.0/(q+1)))
    return tot
def umbral(p):
    L = perdida(p); return L*p/(1+L*p)
print(f'{"puesto p":>9s} {"perdida esperada":>17s} {"umbral r*":>10s}')
for p in [2,3,5,8,10,12,15,20,23,25]:
    print(f'{p:9d} {perdida(p):17.6f} {umbral(p):10.5f}')
print()
print('primer puesto rentable segun la tasa de acierto por candidata insertada:')
for r in [0.0005,0.001,0.002,0.005,0.01,0.02,0.05]:
    pr_ = next((p for p in range(2,26) if r >= umbral(p)), None)
    print(f'  r={r:7.4f} -> puesto {pr_}   ganancia esperada/consulta = {(r/pr_ - (1-r)*perdida(pr_)) if pr_ else 0:+.5f}')
