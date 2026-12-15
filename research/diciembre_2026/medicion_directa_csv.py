"""Ronda 91b - la medicion que cierra todo y no necesita etiquetas: diff de los dos CSV.

El publico y el privado salen de las MISMAS 400 moleculas del test. Tenemos los submission.csv
de B (59681180) y del envio sin VT (59704742). Contar en cuantas de las 400 difiere la lista
mide DIRECTAMENTE la densidad del contraste sobre la poblacion del test. Sin verdad, sin panel.
"""
import math
N_TEST, N_PUB = 400, 130
S = 0.046*N_PUB          # suma |d| que exige el publico observado

print("A) cuantas de las 400 tienen que diferir para que el -0.046 sea un efecto real de VT")
for d in (1.00, 0.80, 0.50, 0.287):
    m_pub = S/d                      # moleculas tocadas entre las 130 publicas
    m_test = m_pub*N_TEST/N_PUB      # extrapolado a las 400
    print(f"   con |d| = {d:.3f}: {m_pub:5.1f} de las 130 publicas  ->  {m_test:5.1f} de las 400")
print(f"   MINIMO absoluto (|d| = 1.00): {S:.1f} de 130 = {S*N_TEST/N_PUB:.0f} de las 400 ({100*S/N_PUB:.1f} %)")

print()
print("B) lo que predice nuestro panel")
print(f"   si VT mueve 12 de 607 = {100*12/607:.2f} %, en 400 del test moveria {12/607*N_TEST:.1f} moleculas")
print(f"   y en las 130 publicas, {12/607*N_PUB:.1f}  ->  exigiria {S/(12/607*N_PUB):.2f} de |d| por molecula: IMPOSIBLE")

print()
print("C) como se lee el resultado del diff, fijado de antemano")
print(f"   >= {S*N_TEST/N_POB if False else S*N_TEST/N_PUB:.0f} de 400 difieren -> el -0.046 PUEDE ser un efecto real de VT;")
print("      la densidad en el test supera la del panel y la tesis de POBLACION queda establecida")
print(f"   <  {S*N_TEST/N_PUB:.0f} de 400 difieren -> el -0.046 NO cabe como efecto de VT;")
print("      hay que buscar el error en la comparacion de puntajes, no en la biologia")

print()
print("D) por que 'ruido' y 'poblacion' NO son alternativas independientes")
def sd(p, d): return math.sqrt(p*d*d/N_PUB)
print("   la sd de la diferencia publica depende de la densidad del contraste:")
for p, d in [(12/607, 0.5), (0.046, 0.8), (0.15, 0.5), (0.2577, 0.6)]:
    print(f"      densidad {100*p:5.2f} %, |d| {d:.2f} -> sd {sd(p,d):.4f}"
          f" -> el -0.046 esta a {0.046/sd(p,d):4.1f} sd")
print("   Para que 'ruido' sea creible hace falta sd grande, y sd grande exige densidad ALTA.")
print("   Pero densidad alta en el test ES la tesis de poblacion. No se puede elegir una sin la otra.")
