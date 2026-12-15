"""Ronda 86 - puede la mezcla de clases explicar la inversion del signo de VT?

Datos (hilo de experimentos):
  quitar VT, panel: +0.025 en las 357 limpias (ninguna en train, clase 2)
                    +0.010 en las 74 limpias timsTOF
                    +0.036 en np250 (248 de 250 en train, clase 1)
  quitar VT, publico: 0.483 frente a 0.532 = -0.049   (ruido publico pareado sd 0.024)

Hipotesis del hilo de papers: la discrepancia la explica el 41 % memorizado (np250).
Prueba: si el efecto del panel transfiere por regimen, el publico predicho es la mezcla
        w1*(efecto en memorizadas) + w2*(efecto en no memorizadas) + f3*(efecto en clase 3).
"""
import math
e1, e2 = 0.036, 0.025          # memorizadas (clase 1) y no memorizadas (clase 2)
e2_tims = 0.010                # el mismo clase 2, pero solo timsTOF
obs = -0.049
SD = 0.024

print("A) mezcla de clase 1 y clase 2 unicamente (f3 = 0)")
for w1 in (0.0, 0.16, 0.26, 0.41, 0.772, 1.0):
    pred = w1*e1 + (1-w1)*e2
    pred_t = w1*e1 + (1-w1)*e2_tims
    print(f"   w1={w1:.3f}  predicho {pred:+.4f} (con clase2=timsTOF {pred_t:+.4f})"
          f"   z del observado {(obs-pred)/SD:+.2f}")
print("   -> el minimo posible sobre todo w1 en [0,1] es"
      f" {min(min(w1*e1+(1-w1)*e2 for w1 in [i/100 for i in range(101)]), min(w1*e1+(1-w1)*e2_tims for w1 in [i/100 for i in range(101)])):+.4f}")
print("   NINGUNA mezcla de clase 1 y clase 2 da un numero negativo. La mezcla no lo explica.")

print()
print("B) hace falta la clase 3? cuanto tendria que perder VT ahi")
for f3 in (0.10, 0.20, 0.39, 0.50):
    for base in (e2, e2_tims):
        x = (obs - (1-f3)*base) / f3
        print(f"   f3={f3:.2f}  base clase1-2={base:+.3f}  ->  efecto en clase 3 = {x:+.4f} de MRR por molecula")
print("   Pero nuestras sondas de generacion pura dieron MRR 0.007 y 0.000 en clase 3 (ronda 76):")
print("   no hay 0.07-0.72 de MRR que perder ahi. La clase 3 NO puede ser la causa.")

print()
print("C) cuanto queda sin explicar por mezcla, en el mejor caso para la hipotesis")
mejor = 0.010   # el escenario mas favorable: todo el test se comporta como el timsTOF clase 2
print(f"   mejor prediccion de mezcla {mejor:+.4f}, observado {obs:+.4f}, residuo {obs-mejor:+.4f}"
      f" = {abs(obs-mejor)/SD:.1f} sd de ruido publico")
