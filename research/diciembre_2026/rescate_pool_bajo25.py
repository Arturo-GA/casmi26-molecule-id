"""Ronda 72 parte 1, aritmetica previa. 21 de las 357 limpias tienen la verdad EN el pool
pero por debajo del puesto 25 (las otras 64 no estan en ningun sitio). Cuanto vale rescatarlas
y cuantas hay que acertar para que un envio nuevo tenga sentido.
"""
N, NR = 357, 21
BLOQ = [(1,1,111),(2,2,54),(3,5,51),(6,25,56),(0,0,85)]

print(f'Panel {N} limpias, MRR 0,44106. Rescatables en el pool: {NR} ({100*NR/N:.1f} %)\n')
print('Valor de rescatar las 21, segun el puesto en que acaben:')
for puesto, etq in ((25,'ultimo puesto'),(20,'puesto 20'),(12,'puesto 12, media de 6-25'),
                    (5,'puesto 5'),(2,'puesto 2'),(1,'primera')):
    g = NR*(1.0/puesto)/N
    print(f'  {etq:<26} +{g:.5f} de MRR  ({1000*g:>5.2f} milesimas)')

print('\nCoste de desplazar: cada insercion saca a la candidata del puesto 25.')
p_r25 = (56/20)/N      # probabilidad de que la verdad este exactamente en el puesto 25
print(f'  P(la verdad este en el puesto 25) ~ {p_r25:.5f} por molecula')
print(f'  coste esperado de 21 desalojos: -{NR*p_r25*(1/25):.6f} de MRR (despreciable)')

print('\nCuantas de las 21 hay que rescatar para ganar una milesima de MRR total')
print('(una milesima = +1,3 puntos de probabilidad de bronce, ronda 70):')
for puesto in (25,20,12,5):
    need = 0.001*N/(1.0/puesto)
    print(f'  si acaban en el puesto {puesto:>2}: hacen falta {need:>5.1f} de las 21')

print('\nTecho absoluto si las 21 acabaran primeras: +%.5f de MRR' % (NR*1.0/N))
print('Techo de las 64 que no estan en ningun sitio: +%.5f, y exige catalogo nuevo' % (64/N))
