"""Ronda 49: coste de intercambiar los puestos 1 y 2 en un subconjunto de moleculas.

Para una molecula, intercambiar 1<->2:
  RR antes = 1*P(verdad en 1) + 0.5*P(verdad en 2)
  RR despues = 0.5*P(verdad en 1) + 1*P(verdad en 2)
  delta = 0.5*(p2 - p1)
Nada mas cambia: el resto de la lista no se mueve. Es la unica operacion que produce
divergencia de CABEZA sin tocar ningun otro puesto.
"""
print("Coste de intercambiar 1<->2, por molecula intercambiada: 0.5*(p2 - p1)")
print("donde p1 = P(la verdad estaba en el puesto 1) y p2 = P(estaba en el 2), EN ESE SUBCONJUNTO.\n")
print(f'{"p1-p2 en el subconjunto":>24s} | ' + ' | '.join(f'{int(f*100):3d}% intercambiado' for f in [0.05,0.10,0.20,0.35,0.50]))
N = 357
for gap in [0.00,0.02,0.05,0.10,0.20,0.40]:
    fila = []
    for f in [0.05,0.10,0.20,0.35,0.50]:
        d = -0.5*gap*f
        fila.append(f'{d:+16.5f}')
    print(f'{gap:24.2f} | ' + ' | '.join(fila))
print()
print("Divergencia de cabeza conseguida = exactamente la fraccion intercambiada.")
print("Comparar con la ronda 37: 19 cabezas distintas de 357 = 5.3%; 35% serian 125 cabezas.")
print()
print("Equivalencia con la ganancia de tener dos finales (ronda 37, reescalada a 357):")
for f,n in [(0.053,19),(0.10,36),(0.20,71),(0.35,125),(0.50,178)]:
    # interpolacion grosera de la tabla de la ronda 37 (5->+0.0022, 25->+0.0049, 75->+0.0083, 275->+0.0160)
    print(f'  {int(f*100):3d}% ({n:3d} cabezas) -> ganancia de tener dos finales del orden de ', end='')
    if n<=5: print('+0.002')
    elif n<=25: print('+0.005')
    elif n<=75: print('+0.008')
    elif n<=150: print('+0.011')
    else: print('+0.014')
