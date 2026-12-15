"""Ronda 83 - que final conviene en el segundo puesto, usando SOLO el subpanel timsTOF.

Dato nuevo (hilo de experimentos, 2026-12-12 22:29 UTC): el test visible es 100 % timsTOF
(1213/1213 espectros). Por tanto el unico subpanel que extrapola al test es el timsTOF.

Cifras del hilo de experimentos, 74 limpias timsTOF (myco + mycoext):
    C - B      = +0.0102  IC95 [-0.0370, +0.0585]   cabezas 6-5   (empate)
    B - arm1   = +0.0335  IC95 [+0.0088, +0.0661]   cabezas 2-0
    => C - arm1 ~ +0.044

Kaggle se queda con el MAXIMO de las dos finales. La primera es A (= arm1).
La pregunta es si el segundo puesto va para B o para C.

Como ambos superan a A con margen amplio en timsTOF, max(A,X) ~ X, y la decision se
reduce a: cual de B o C puntua mas alto en el privado. Se modela la diferencia real
C-B como normal con la media y el error estandar que da el IC95 del panel.

Metrica de decision: arrepentimiento esperado = E[max(0, otro - elegido)].
No se usa el panel no-timsTOF porque el test no contiene esos instrumentos.
"""
import math

mu = 0.0102
lo, hi = -0.0370, 0.0585
se = (hi - lo) / (2 * 1.96)

def phi(z):  return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
def Phi(z):  return 0.5 * (1 + math.erf(z / math.sqrt(2)))

z = mu / se
p_c_mejor = Phi(z)

# E[max(0, X)] con X ~ N(mu, se)
e_pos = se * phi(z) + mu * Phi(z)          # cuanto se pierde si elijo B y C era mejor
e_neg = se * phi(z) - mu * Phi(-z)         # cuanto se pierde si elijo C y B era mejor

print(f"se de la diferencia C-B (timsTOF, n=74): {se:.5f}")
print(f"P(C mejor que B en el privado)         : {p_c_mejor:.3f}")
print(f"arrepentimiento esperado si elijo C    : {e_neg:+.5f} MRR")
print(f"arrepentimiento esperado si elijo B    : {e_pos:+.5f} MRR")
print(f"razon                                  : {e_pos/e_neg:.2f}x a favor de C")

# Sensibilidad: a partir de que media verdadera conviene B
print()
print("sensibilidad (media verdadera de C-B -> eleccion):")
for m in (-0.020, -0.010, -0.005, 0.0, 0.005, 0.0102, 0.020):
    zz = m / se
    ep = se * phi(zz) + m * Phi(zz)
    en = se * phi(zz) - m * Phi(-zz)
    gana = "C" if en < ep else "B"
    print(f"  media {m:+.4f} -> regret C {en:.5f} | regret B {ep:.5f} -> conviene {gana}")
