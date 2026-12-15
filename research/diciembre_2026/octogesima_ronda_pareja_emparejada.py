"""Ronda 80. Con los replays correctamente emparejados (w_nostrat/submission_arm1.csv
frente a w_base/submission_arm1.csv).
"""
E_NO1 = 0.18133; N = 357
print('1. Coherencia interna de los tres deltas en limpias')
BA, CB, CA = 0.01881, 0.01964, 0.0385
print(f'  B-A {BA:+.5f}  +  C-B {CB:+.5f}  =  {BA+CB:+.5f}   |  C-A medido {CA:+.5f}')
print('  cuadra, asi que los tres estan en la misma escala.\n')

print('2. Cabezas netas por 0,819 frente a lo medido')
for etq, g, p, med in (('B vs A', 7, 0, BA), ('C vs B', 21, 14, CB), ('C vs A', 27, 13, CA)):
    print(f'  {etq}: {g}-{p} netas {g-p:+d} -> {(g-p)*(1-E_NO1)/N:+.5f} | medido {med:+.5f}')

print('\n3. La diferencia cualitativa entre B y C')
print('  B: +0,0188 sobre A, 7 cabezas ganadas y 0 perdidas, y positiva tambien en mfsa')
print('     (+0,00917) sin cambiar ninguna cabeza. No pierde en ningun subpanel.')
print('  C: +0,0385 sobre A, pero su ventaja esta concentrada en ciead (+0,032) y')
print('     mycoext (+0,040), y PIERDE en np250 (-0,00229), myco (-0,00351) y mfsa (-0,01236).')

print('\n4. C frente a B trasladado, separando clase 1 (np250) y clase 2 (limpias)')
d1, d2 = -0.00229, 0.01964
print(f"{'f1':>6}{'f2':>6}{'C-B':>10}")
for f1,f2 in ((0.49,0.12),(0.42,0.28),(0.34,0.46),(0.26,0.64),(0.18,0.82)):
    print(f'{f1:>6.2f}{f2:>6.2f}{f1*d1+f2*d2:>+10.5f}')
print('  Con el IC95 de C-B en limpias [+0,00085, +0,03845], el extremo inferior deja')
print('  C-B practicamente en cero o negativo en las filas con mucha clase 1.')

print('\n5. Lo mismo para B frente a A')
d1b, d2b = 0.94370-0.93603, BA
print(f"{'f1':>6}{'f2':>6}{'B-A':>10}")
for f1,f2 in ((0.49,0.12),(0.42,0.28),(0.34,0.46),(0.26,0.64),(0.18,0.82)):
    print(f'{f1:>6.2f}{f2:>6.2f}{f1*d1b+f2*d2b:>+10.5f}')
print('  B gana en las dos clases, asi que su traslado es positivo en todas las filas.')
