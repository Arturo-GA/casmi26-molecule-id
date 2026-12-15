"""Contra un empate de 1.035 equipos, un cambio delta>=0 es estrictamente dominante:
o empatamos (y conservamos el desempate por antiguedad) o los superamos a TODOS.
Pregunta: con que probabilidad la limpieza de puestos muertos produce una mejora ESTRICTA
en el privado (275 moleculas), no solo en el panel (607)?"""
import random, statistics
NQ_PANEL, NPRIV, TOP1, TOP25, MUERTOS, SLOTS = 607, 275, 326, 500, 50, 25
def rangos():
    n=TOP25-TOP1; w=[1.0/r for r in range(2,SLOTS+1)]; s=sum(w)
    rg=[1]*TOP1
    for i,x in enumerate(w): rg += [i+2]*max(1,round(n*x/s))
    rg += [0]*(NQ_PANEL-len(rg)); return rg[:NQ_PANEL]
RG=rangos()
def sim(reps=20000):
    estricta=0; gan=[]
    for s in range(reps):
        rng=random.Random(s)
        # los 50 muertos caen en 50 pares (consulta, puesto) al azar del panel;
        # solo los que caen en las 275 privadas cuentan
        g=0.0
        for _ in range(MUERTOS):
            q=rng.randrange(NQ_PANEL)
            if rng.random() > NPRIV/NQ_PANEL: continue   # esa consulta no esta en el privado
            p=rng.randrange(1,SLOTS+1); r=RG[q]
            if r and p<r: g += 1.0/(r-1)-1.0/r
        if g>0: estricta+=1
        gan.append(g/NPRIV)
    return estricta/reps, statistics.mean(gan)
pe, g = sim()
print(f'puestos muertos recuperables: {MUERTOS} medidos sobre el panel de {NQ_PANEL}')
print(f'fraccion que cae en el privado de {NPRIV}: {NPRIV/NQ_PANEL:.2f}')
print(f'P(mejora ESTRICTA en el privado) = {pe:.3f}')
print(f'ganancia media de MRR privado    = {g:+.5f}')
print()
print('Interpretacion con el tablero real (1.035 equipos empatados en 0,532, bronce en el 730):')
print(f'  con prob {pe:.2f} superamos a los 1.035 -> rango <= 423 (roza la plata)')
print(f'  con prob {1-pe:.2f} empatamos igual que hoy -> seguimos en el 637, dentro del bronce')
print('  nunca peor: el cambio solo vacia puestos que no podian acertar')
