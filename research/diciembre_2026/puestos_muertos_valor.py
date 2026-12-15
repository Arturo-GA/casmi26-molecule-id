"""Cuanto valen los 50 puestos muertos recuperables de 15.175, con la distribucion
de rangos del panel (607 consultas: 326 en el puesto 1, 500 en el top-25)."""
import random, statistics
NQ, TOP1, TOP25, MUERTOS, SLOTS = 607, 326, 500, 50, 25

def reparto(modo):
    """rangos de las 174 consultas que estan en 2..25"""
    n = TOP25 - TOP1
    if modo=='decae':  w=[1.0/r for r in range(2,SLOTS+1)]
    elif modo=='plano': w=[1.0]*(SLOTS-1)
    else:              w=[float(r) for r in range(2,SLOTS+1)]   # concentrado al fondo
    s=sum(w); return [max(1,round(n*x/s)) for x in w]

def valor(modo, reps=4000):
    rep = reparto(modo)
    rangos = [1]*TOP1
    for i,c in enumerate(rep): rangos += [i+2]*c
    rangos += [0]*(NQ-len(rangos))            # 0 = fuera del top-25, no puntua
    tot=[]
    for s in range(reps):
        rng=random.Random(s)
        # 50 puestos muertos repartidos al azar entre las 607 listas y los 25 puestos
        g=0.0
        for _ in range(MUERTOS):
            q = rng.randrange(NQ); p = rng.randrange(1,SLOTS+1)
            r = rangos[q]
            if r==0:
                # la respuesta no esta: vaciar un puesto puede meter la 26 -> despreciable
                continue
            if p < r:                          # el muerto esta por encima: la respuesta sube
                g += 1.0/(r-1) - 1.0/r
        tot.append(g/NQ)
    return statistics.mean(tot), statistics.stdev(tot)

print(f'panel {NQ} consultas, {TOP1} en el puesto 1, {TOP25} en el top-25, {MUERTOS} puestos muertos')
print(f'{"reparto de rangos 2..25":26s} {"delta MRR":>11s} {"sd":>9s}')
for modo,nombre in [('decae','decae como 1/r'),('plano','uniforme'),('fondo','concentrado al fondo')]:
    m,sd = valor(modo)
    print(f'{nombre:26s} {m:+11.5f} {sd:9.5f}')
print()
# cota superior: los 50 muertos caen todos justo encima de una respuesta en el puesto 2
print(f'cota superior absoluta (los 50 justo encima de una respuesta en el puesto 2): {50*0.5/NQ:+.5f}')
print(f'cota si todas las respuestas afectadas estan en el puesto 5: {50*(1/4-1/5)/NQ:+.5f}')
