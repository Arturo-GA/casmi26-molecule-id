"""Ronda 91 - CORRECCION a mi ronda 82: el ruido publico depende del contraste.

En la ronda 82 use sd 0.024 para toda comparacion. Eso se calculo remuestreando las
diferencias por molecula de un contraste MUY divergente (C frente a A, 92 cabezas de 357).
Para un contraste que mueve pocas moleculas, casi todas las diferencias son CERO y la sd
del promedio sobre 130 es mucho menor. Usar 0.024 ahi infla el ruido y hace parecer azar
lo que no lo es.
"""
import math
N_PUB = 130

def sd_contraste(frac_movidas, d_tipico):
    # d por molecula: 0 con prob (1-p), +-d_tipico con prob p. var = p*d^2 (media ~0)
    var = frac_movidas * d_tipico**2
    return math.sqrt(var / N_PUB)

print("sd de la diferencia publica, segun cuanto diverja el contraste")
print(f"{'frac. movidas':>14} {'|d| tipico':>11} {'sd publica':>11}   ejemplo")
casos = [
    (92/357, 0.60, "C frente a A (muy divergente) -> de aqui salio el 0.024"),
    (12/607, 0.50, "quitar VT o STRAT, si de verdad mueve 12 de 607"),
    (0.046,  0.80, "lo minimo que el publico exige para dar -0.046"),
    (0.20,   0.30, "una capa que tocara el 20 % con movimientos moderados"),
]
for p, d, ej in casos:
    print(f"{p:14.4f} {d:11.2f} {sd_contraste(p,d):11.4f}   {ej}")

print()
print("consecuencias, con el contraste 'quitar VT encima de B'")
for p, d in [(12/607, 0.50), (12/607, 0.80)]:
    sd = sd_contraste(p, d)
    print(f"   si mueve {p*100:.1f} % con |d|={d:.2f}: sd {sd:.4f} -> el -0.046 esta a {0.046/sd:.1f} sd. NO es ruido.")

print()
print("y la cota aritmetica, que es lo decisivo:")
mov = (12/607)*N_PUB
print(f"   si mueve 12 de 607 = {12/607*100:.2f} %, en 130 publicas toca {mov:.1f} moleculas")
print(f"   para dar -0.046 hace falta suma |d| = {0.046*N_PUB:.2f}")
print(f"   es decir {0.046*N_PUB/mov:.2f} por molecula tocada  -> IMPOSIBLE (el maximo es 1.00)")
print()
print("   -> o el conteo de moleculas movidas es erroneo, o VT toca en el test una")
print("      fraccion MUCHO mayor que en nuestro panel. No se arregla con ruido.")
