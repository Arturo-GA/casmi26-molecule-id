"""Ronda 91 - si el panel dice ~0 en los TRES regimenes, que queda del -0.046?

Incremento 'quitar VT encima de B' en el panel (cifras de la PC, pendientes de etiqueta):
   357 limpias (clase 2, no memorizadas) : +0.00684
   74 timsTOF  (instrumento del test)    :  0.00000  (cero moleculas movidas)
   250 np250   (clase 1, memorizadas)    : +0.00562
Publico (~130 moleculas)                 : -0.04600   con sd 0.024
"""
import math
def Phi(z): return 0.5*(1+math.erf(z/math.sqrt(2)))
SD = 0.024
obs = -0.046
z = obs/SD
p1 = Phi(z)
print(f"A) el publico solo: z = {z:+.2f}, p de una cola = {p1:.4f}")

print()
print("B) efecto de mirar en otro lado: cuantos envios puntuados tenemos")
print("   conocidos: A 0.532, 508 0.532, B 0.529, sinVT 0.483, 'VT en todas' 0.531, mas otros de anoche")
for k in (3, 6, 10, 15):
    pk = 1-(1-p1)**k
    print(f"   con {k:2d} comparaciones, P(al menos una tan baja por azar) = {pk:.3f}")

print()
print("C) que explicaciones quedan excluidas por el panel")
for reg, val in [("clase 1 memorizada (np250)", +0.00562),
                 ("clase 2 no memorizada (357)", +0.00684),
                 ("instrumento del test (74 timsTOF)", 0.00000)]:
    print(f"   {reg:34s}: {val:+.5f}  -> no es aqui")
print("   clase 3: nuestro MRR ahi es 0.007-0.000, asi que quitar VT puede costar")
print(f"            como mucho 0.007 x 50.7 / 130 = {0.007*50.7/130:+.5f}. No alcanza.")
print("   contaminacion: descartada en R71.")

print()
print("D) suma |d| requerida frente a lo que el panel permite")
print(f"   el publico exige suma |d| = {abs(obs)*130:.2f} sobre 130")
print(f"   el panel, en 607 moleculas de tres regimenes, mide un incremento medio de")
m = (357*0.00684 + 250*0.00562)/607
print(f"   {m:+.5f}, es decir del signo CONTRARIO y 10 veces menor en magnitud")
