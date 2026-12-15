"""Ronda 85 - que hacer con la calibracion panel->publico.

Dos puntos de calibracion (hilo de experimentos):
   sin VT    : panel +0.025 limpias / +0.010 / +0.036 ; publico 0.483 vs 0.532 = -0.049
   sin STRAT : panel +0.019                            ; publico 0.529 vs 0.532 = -0.003
Ruido publico pareado (ronda 82): sd 0.024.
"""
import math
def Phi(z): return 0.5*(1+math.erf(z/math.sqrt(2)))
SD_PUB = 0.024

print("A) que tan solido es cada punto de calibracion (z del publico frente a cero)")
for nombre, panel, pub in [("sin VT", 0.025, -0.049), ("sin STRAT", 0.019, -0.003)]:
    print(f"   {nombre:10s} panel {panel:+.3f}  publico {pub:+.3f}  z {pub/SD_PUB:+.2f}"
          f"  P(efecto real <= 0) {Phi(-pub/SD_PUB if pub>0 else abs(pub)/SD_PUB):.3f}")
print("   -> uno negativo solido (-2.0 sd) y uno indistinguible de cero. 2 de 2 con signo negativo.")

print()
print("B) sesgo aparente panel->publico (promedio de los dos puntos)")
panel_m = (0.025 + 0.019)/2
pub_m   = (-0.049 + -0.003)/2
print(f"   panel medio {panel_m:+.4f}   publico medio {pub_m:+.4f}   sesgo {pub_m-panel_m:+.4f}")
print("   con n=2 el intervalo es inutil; lo unico firme es el signo, 2 de 2.")

print()
print("C) umbral optimo para el filtro de C, segun la previa que se le de a C-B")
print("   offset = -mu * sd_pub^2 / se_previa^2 ; publico de B = 0.529")
for se_prev in (0.0244, 0.0300, 0.0400):
    fila = []
    for mu in (0.0082, 0.0070, 0.0, -0.0150, -0.0250):
        off = -mu * SD_PUB**2 / se_prev**2
        fila.append(f"mu {mu:+.4f} -> {0.529+off:.4f}")
    print(f"   se previa {se_prev:.4f}: " + " | ".join(fila))
