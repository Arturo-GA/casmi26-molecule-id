"""Ronda 93b - cuando un 'cero' en 74 listas no significa nada.

Papers aporta: el brazo 1 mueve 20 consultas de 357 y Exp64 mueve 38.
Pregunta: con esas densidades, que probabilidad hay de ver CERO en una muestra de 74?
"""
import math
for nombre, m in [("brazo 1", 20), ("Exp64", 38)]:
    p = m/357
    print(f"{nombre}: mueve {m} de 357 = {100*p:.2f} %")
    print(f"   P(cero moleculas movidas en 74) = {(1-p)**74:.4f}")
    for frac in (1.0, 0.5, 0.33):
        ph = p*frac
        print(f"   si solo {100*frac:3.0f} % de las movidas cambia de cabeza (p={100*ph:.2f} %):"
              f"  P(cero cabezas en 74) = {(1-ph)**74:.4f}")
    print()
print("Lectura: con densidades del 5-11 %, ver CERO MOLECULAS movidas en 74 es raro (1-3 %).")
print("Pero ver CERO CAMBIOS DE CABEZA es perfectamente normal en cuanto solo una parte")
print("de las movidas toca la cabeza. Confirma el punto de papers y refuerza que la")
print("ambiguedad moleculas/cabezas es la que decide, no una cuestion de matiz.")
