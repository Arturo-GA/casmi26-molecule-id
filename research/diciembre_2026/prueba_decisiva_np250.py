"""Ronda 89 - verificacion del argumento binomial de papers y la prueba que lo decide.

Contraste: "sin STRAT + sin VT" frente a B.
  panel 74 timsTOF limpias : 0.0000, CERO moleculas movidas
  publico ~130             : -0.046
"""
import math
print("A) verificacion de las cifras de papers")
print(f"   suma |d| que exige el publico: 0.046 * 130 = {0.046*130:.2f}")
for d in (1.00, 0.744, 0.50, 0.30):
    m = 0.046*130/d
    print(f"   |d|={d:.3f} -> {m:5.1f} moleculas tocadas -> p = {100*m/130:5.2f} %")
print()
print("B) cota por arriba de p al ver 0 movidas de n, y potencia")
for n in (74, 250, 324):
    c95 = 1-math.exp(math.log(0.05)/n)
    c99 = 1-math.exp(math.log(0.01)/n)
    print(f"   0 de {n:3d}: p <= {100*c95:.2f} % al 95 %   |   p <= {100*c99:.2f} % al 99 %")
print()
print("C) P(ver 0 movidas | p) en cada panel")
for n in (74, 250):
    fila = [f"p={100*p:.1f}% -> {(1-p)**n:.4f}" for p in (0.046, 0.06, 0.09, 0.153)]
    print(f"   n={n:3d}: " + " | ".join(fila))
print()
print("D) por que np250 decide entre 'poblacion' y 'clase 1'")
print("   Las 74 son timsTOF y NO memorizadas (ninguna en train).")
print("   np250 es timsTOF y SI memorizada (248 de 250 en train).")
print("   Si VT actua sobre aciertos de libreria, las 74 son ciegas POR CLASE, no por poblacion.")
print("   Prueba: el mismo contraste restringido a np250.")
print("     - si mueve moleculas ahi  -> ceguera de CLASE; la tesis de poblacion se debilita")
print("     - si tampoco mueve nada   -> p <= 1.19 % al 95 %, y la tesis de poblacion queda firme")
print("   Ventaja extra: 250 da mucha mas potencia que 74.")
