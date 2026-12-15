"""Ronda 71. Donde estan los puntos que faltan, con el reparto real de la verdad
en las 357 limpias del replay de A (MRR 0,44106). Datos del hilo de experimentos.
"""
N = 357
MRR = 0.44106
# (etiqueta, n, rango de puestos)
GRUPOS = [('puesto 1', 111, (1,1)), ('puesto 2', 54, (2,2)),
          ('puestos 3-5', 51, (3,5)), ('puestos 6-25', 56, (6,25)),
          ('fuera de lista', 85, None)]
assert sum(n for _,n,_ in GRUPOS) == N

def rr_medio(lo, hi):
    """1/r promediado sobre el rango, suponiendo reparto uniforme de puestos."""
    return sum(1.0/r for r in range(lo, hi+1))/(hi-lo+1)

print(f'Panel: {N} moleculas limpias, MRR observado {MRR:.5f}\n')
print(f"{'grupo':<16}{'n':>5}{'%':>7}{'1/r medio':>11}{'aporta hoy':>12}{'si subiera a 1':>16}")
aporta_total = 0.0
for etq, n, rango in GRUPOS:
    if rango is None:
        aporta = 0.0; rrm = 0.0
    else:
        rrm = rr_medio(*rango); aporta = n*rrm/N
    aporta_total += aporta
    techo = n*(1.0-rrm)/N
    print(f'{etq:<16}{n:>5}{100*n/N:>6.1f}%{rrm:>11.4f}{aporta:>12.5f}{techo:>+16.5f}')
print(f"{'suma':<16}{N:>5}{'':>7}{'':>11}{aporta_total:>12.5f}")
print(f'(el MRR reconstruido {aporta_total:.5f} frente al observado {MRR:.5f}: '
      f'diferencia {aporta_total-MRR:+.5f}, por suponer reparto uniforme dentro de cada rango)\n')

dentro = N - 85
print(f'Techo de reordenar sin recuperar nada: {dentro}/{N} = {dentro/N:.5f}')
print(f'  margen que queda dentro de la lista: {dentro/N - MRR:+.5f}')
print(f'Techo de recuperar las 85 que faltan: {85/N:+.5f} adicionales\n')

print('Valor de cada bolsa, en milesimas de MRR total y en puntos de bronce')
print('(a 1,3 puntos porcentuales por milesima, ronda 70):')
for etq, n, rango in GRUPOS:
    if rango is None:
        g = 85/N
    else:
        g = n*(1.0-rr_medio(*rango))/N
    print(f'  {etq:<16} {1000*g:>7.1f} milesimas  ->  {1.3*1000*g:>6.1f} puntos de bronce')
