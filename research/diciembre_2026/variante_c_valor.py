"""Ronda 77. Vale la variante C un hueco de envio y, en su caso, un hueco de final?
Datos de experimentos (replays): MRR en las 357 limpias A 0,44106 B 0,45660 C 0,49386;
en np250 A 0,93603 B 0,94370 C 0,94141.
C frente a A en limpias +0,0528 [+0,0300, +0,0763], 36 cabezas ganadas y 13 perdidas.
C frente a B' limpias +0,0058 [-0,0089, +0,0216]; np250 -0,0142 [-0,0250, -0,0046].
"""
A_L, B_L, C_L = 0.44106, 0.45660, 0.49386
A_N, B_N, C_N = 0.93603, 0.94370, 0.94141
print('Panel limpio (clase 2):   A %.5f   B %.5f   C %.5f' % (A_L,B_L,C_L))
print('np250 (memorizadas, clase 1): A %.5f   B %.5f   C %.5f' % (A_N,B_N,C_N))
print('  C sobre A en limpias %+.5f | C sobre B en limpias %+.5f' % (C_L-A_L, C_L-B_L))
print('  C sobre A en np250  %+.5f | C sobre B en np250  %+.5f' % (C_N-A_N, C_N-B_N))
print('  B sobre A en limpias %+.5f (lo que teniamos como la mejor ventaja medida)\n' % (B_L-A_L))

print('Traslado al test, segun la fraccion de clase 2 (la de clase 1 la tratamos como np250):')
print(f"{'f2':>6}{'f1':>6}{'C-A':>10}{'C-B':>10}")
for f2,f1 in ((0.12,0.49),(0.28,0.42),(0.46,0.34),(0.64,0.26),(0.82,0.18)):
    gca = f2*(C_L-A_L) + f1*(C_N-A_N)
    gcb = f2*(C_L-B_L) + f1*(C_N-B_N)
    print(f'{f2:>6.2f}{f1:>6.2f}{gca:>+10.5f}{gcb:>+10.5f}')
print('  (filas tomadas de la inversion de la ronda 76; el resto hasta 1 es clase 3,')
print('   donde los tres valen ~0,03 y la diferencia entre ellos es despreciable)\n')

print('El cheque que bloquea todo: la linea base de Codex')
disc = 0.014
print(f'  experimentos avisa que el A de Codex vale +{disc:.3f} mas que el nuestro en limpias.')
print(f'  si el +0,0528 se midio contra ESE A, C sobre nuestro A seria {C_L-A_L:+.4f} igual,')
print(f'  pero si el 0,49386 de C se midio en el replay de Codex, entonces frente a su A')
print(f'  (0,{int(round((A_L+disc)*100000))}) la ventaja real seria {C_L-(A_L+disc):+.4f}, no {C_L-A_L:+.4f}.')
print('  Son conclusiones distintas: hay que fijar en que replay se midio cada numero')
print('  antes de gastar un envio.\n')

print('Coherencia con el aviso del foro (sghwr): mejoras limpias que no se trasladan al publico.')
print('  Nuestro propio historial lo confirma: 12 envios de linaje A dentro de 0,003 de rango,')
print('  y la unica forma de saber si una ventaja de panel se traslada es el publico.')
