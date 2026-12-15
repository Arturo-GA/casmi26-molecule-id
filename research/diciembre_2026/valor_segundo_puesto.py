"""Ronda 86b - cuanto vale B en el segundo puesto, usando SOLO su propio publico.

Con maximo de dos finales, el segundo puesto vale E[(X - A)+].
Publicos: A 0.532, B 0.529, '508' 0.532, 'VT en todas' 0.531.
Ruido pareado del publico sd 0.024 (ronda 82); el publico es una medicion ruidosa de la
diferencia verdadera, asi que se usa como media con esa misma sd.
"""
import math
def phi(z): return math.exp(-0.5*z*z)/math.sqrt(2*math.pi)
def Phi(z): return 0.5*(1+math.erf(z/math.sqrt(2)))
SD = 0.024
A = 0.532

print("valor esperado del segundo puesto, E[(X-A)+], por su propio publico")
for nombre, pub in [("B (59681180)",0.529), ("VT en todas (59724575)",0.531),
                    ("508 tail_only",0.532), ("C si sale 0.529",0.529), ("C si sale 0.540",0.540)]:
    mu = pub - A
    z = mu/SD
    val = SD*phi(z) + mu*Phi(z)
    print(f"   {nombre:24s} publico {pub:.3f}  delta {mu:+.4f}  P(>A) {Phi(z):.3f}  valor {val:+.5f}")

print()
print("comparado con el panel timsTOF de B (+0.0335), que el publico de B contradice:")
mu = 0.0335
print(f"   si el panel tuviera razon: valor {SD*phi(mu/SD)+mu*Phi(mu/SD):+.5f}  (4x mas)")
print("   pero no hace falta el panel: el publico de B es una medicion directa en el test real.")
