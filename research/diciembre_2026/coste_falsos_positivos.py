"""Ronda 72 parte 1. Coste de un falso positivo de una regla de insercion, segun el puesto
en que inserte, en MRR del panel de 357. Corrige un error de escala de mi primer calculo:
la perdida por molecula hay que dividirla entre las 357 del panel.
"""
N = 357
ranks = {1:111.0, 2:54.0}
for r in range(3,6): ranks[r] = 51/3
for r in range(6,26): ranks[r] = 56/20
GAN = 0.00098   # rescatar 7 de las 21 al puesto 20 = +1 milesima de MRR

print('En las 21 buenas el coste de insertar es CERO: la verdad no esta en la lista,')
print('asi que la candidata desalojada no puede ser la verdad.\n')
print(f"{'insercion':<24}{'perdida de RR':>15}{'coste en MRR':>15}{'falsos que tolera':>20}")
for pos, etq in ((1,'de cabeza'),(2,'en el puesto 2'),(6,'en el puesto 6'),
                 (12,'en el puesto 12'),(20,'en el puesto 20'),(25,'al final, puesto 25')):
    perd = sum((n/N)*(1.0/r - 1.0/(r+1)) for r,n in ranks.items() if r >= pos)
    coste = perd/N
    print(f'{etq:<24}{perd:>15.6f}{coste:>15.8f}{GAN/coste:>20.0f}')
print()
print('Lectura: una regla que inserte de cabeza necesita precision casi perfecta')
print('(2 falsos positivos se comen la ganancia de rescatar 7 de 21). Una regla que')
print('inserte solo en la cola tolera miles de falsos positivos: es practicamente gratis.')
