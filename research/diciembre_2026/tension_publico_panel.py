"""Ronda 83b - tension entre el publico (medido en el test real) y el panel (librerias ajenas).

Observado en el leaderboard publico: B queda 0.003 POR DEBAJO de A.
Panel completo 357 limpias            : B - A = +0.0160 (sd del submuestreo a 130 = 0.0099)
Panel solo timsTOF 74 limpias         : B - A = +0.0335 (se del propio panel = 0.0146)

El publico son ~130 moleculas del mismo test; el submuestreo pareado de la ronda 82 da la
sd que tendria la diferencia publica SI la diferencia verdadera fuese la del panel.
Para el corte timsTOF hay que sumar las dos fuentes de ruido: el submuestreo publico y el
error del propio panel (n=74).
"""
import math
obs = -0.003

def z_y_p(delta_panel, sd_sub, se_panel=0.0):
    sd = math.sqrt(sd_sub**2 + se_panel**2)
    z = (obs - delta_panel) / sd
    p = 0.5 * (1 + math.erf(z / math.sqrt(2)))   # cola inferior
    return sd, z, p

for nombre, d, sdsub, sep in [
    ("panel 357 completo", 0.0160, 0.0099, 0.0),
    ("panel 357, con error del panel", 0.0160, 0.0099, 0.0069),
    ("panel timsTOF 74", 0.0335, 0.0099, 0.0146),
]:
    sd, z, p = z_y_p(d, sdsub, sep)
    print(f"{nombre:32s} delta {d:+.4f}  sd total {sd:.4f}  z {z:+.2f}  P(ver <= -0.003) {p:.4f}")
