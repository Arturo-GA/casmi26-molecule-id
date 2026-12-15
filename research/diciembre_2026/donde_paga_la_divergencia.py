"""Ronda 74. En que subconjuntos paga la divergencia entre A y B.
Resultado exacto, sin simular: en una molecula divergente la pareja solo gana cuando
la cabeza de B acierta y la de A no. Si acierta la de A, el maximo ya lo daba A y la
ganancia es cero. Si no acierta ninguna, las dos listas valen casi lo mismo.
"""
N = 357
BLOQ = [(1,1,111),(2,2,54),(3,5,51),(6,25,56),(0,0,85)]

def e_rr(excluir_top1=False):
    tot = s = 0.0
    for lo,hi,n in BLOQ:
        if excluir_top1 and lo == 1: continue
        tot += n
        if lo == 0: continue
        s += n*(sum(1.0/r for r in range(lo,hi+1))/(hi-lo+1))
    return s/tot

E_ALL = e_rr(); E_NO1 = e_rr(True)
print(f'E[RR] del panel = {E_ALL:.5f}   E[RR | la verdad no es la cabeza] = {E_NO1:.5f}')
print(f'Ganancia por molecula divergente cuando la cabeza de B acierta y la de A no:'
      f' 1 - {E_NO1:.5f} = {1-E_NO1:.5f}\n')

print('Cota superior (oraculo por molecula, inalcanzable: el maximo se toma sobre el TOTAL)')
print(f"{'b':>7}" + ''.join(f'{k:>10}' for k in (5,19,40,80,150)))
for b in (0.10,0.20,0.311,0.40):
    fila = [b*(1-E_NO1)*k/275 for k in (5,19,40,80,150)]
    print(f'{b:>7.3f}' + ''.join(f'{v:>10.5f}' for v in fila))
print('\nLo medido en la ronda 72.2 (max sobre el total) para b=0,311, k=19: +0,00433,')
print(f'o sea el {100*0.00433/(0.311*(1-E_NO1)*19/275):.0f} % de esa cota.\n')

print('Donde vive la divergencia, con lo que sabemos del codigo:')
print(' - la guarda _LIB_GUARD = 0,825 bloquea la cabeza cuando hay acierto fuerte de')
print('   biblioteca, asi que ahi A y B coinciden por construccion: cero divergencia.')
print(' - STRAT reordena 351 de 607 listas y no cambia ninguna cabeza, asi que las 19')
print('   divergencias las producen capas que leen posiciones de los puestos 2-25.')
print(' - si la verdad esta fuera de la lista (85/357 = %.1f %%), las dos listas valen' % (100*85/357))
print('   casi cero y la divergencia no paga.')
print('\nConclusion: la divergencia solo puede pagar en la interseccion de dos condiciones,')
print('lib_max < 0,825 (cabeza no bloqueada) y verdad dentro de la lista (%.1f %% del panel).' % (100*272/357))
