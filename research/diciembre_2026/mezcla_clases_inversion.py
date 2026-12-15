"""Ronda 76. Invertir nuestro puntaje publico para acotar la mezcla de clases.
MRR_total = f1*m1 + f2*m2 + f3*m3, con f1+f2+f3 = 1.
Entradas: nuestro publico 0,532 y nuestros MRR condicionales estimados.
"""
LB = 0.532
print('Definiciones del anfitrion (docs/COMPETITION.md, leidas de primera mano):')
print('  clase 1: tiene espectros de referencia publicos -> busqueda en libreria')
print('  clase 2: estructura en PubChem/COCONUT pero sin espectros -> recuperacion + ranking')
print('  clase 3: estructura NO esta en PubChem (ni en COCONUT) -> de novo')
print('Estimacion que circula en el foro, por sondeo del leaderboard: 16 / 45 / 39.\n')

# MRR condicionales nuestros, con su procedencia
M1 = 0.95   # clase 1: acierto de biblioteca; np250 (memorizadas) da MRR ~0,94 en el puesto 1
M2 = 0.441  # clase 2: nuestro panel de 357 limpias, estructura hallable y sin espectros
M3 = 0.03   # clase 3: canal de generacion, E8 MRR@25 0,02-0,04; sondas de LB 0,007 y 0,000

print(f'Nuestros condicionales: m1 = {M1}, m2 = {M2}, m3 = {M3}')
print(f'  m1 de np250 (memorizadas), m2 del panel de 357 limpias, m3 de E8 y de las')
print(f'  dos sondas de generacion pura enviadas (59467886 = 0,007 y 59416579 = 0,000).\n')

print('Si la mezcla fuera 16 / 45 / 39, nuestro publico deberia ser:')
pred = 0.16*M1 + 0.45*M2 + 0.39*M3
print(f'  0,16*{M1} + 0,45*{M2} + 0,39*{M3} = {pred:.4f}   (observado {LB})')
print(f'  diferencia {pred-LB:+.4f}\n')

print('Despejando f1 para cada f3 posible (con f2 = 1 - f1 - f3):')
print(f"{'f3':>7}{'f1':>9}{'f2':>9}")
for f3 in (0.00,0.05,0.10,0.20,0.30,0.39,0.50):
    # LB = f1*M1 + (1-f1-f3)*M2 + f3*M3  ->  f1*(M1-M2) = LB - M2 + f3*(M2-M3)
    f1 = (LB - M2 + f3*(M2-M3))/(M1-M2)
    f2 = 1-f1-f3
    marca = '' if 0 <= f1 <= 1 and f2 >= 0 else '   <- imposible'
    print(f'{f3:>7.2f}{f1:>9.3f}{f2:>9.3f}{marca}')

print('\nLectura: con nuestros condicionales, un 39 % de clase 3 exige f1 ~ 0,49 y f2 ~ 0,12,')
print('que contradice el 45 % de clase 2 de la estimacion del foro. Las dos cosas no caben.')
print('O la mezcla no es 16/45/39, o nuestro m2 en el test es muy superior al 0,441 del panel.')
