"""Ronda 88 - descomposicion de la falla de calibracion, con la aclaracion de experimentos.

Aclaracion (23:13 UTC): el 0.00000 con cero cabezas en las 74 timsTOF era de
"sin STRAT + sin VT" FRENTE A B (= sin STRAT). Y "las mismas 12 moleculas" era que
quitar VT y quitar STRAT, cada una frente a arm1, mueven el mismo conjunto.
Es decir: VT y STRAT actuan sobre las mismas moleculas y sus efectos NO son aditivos.

Publicos: A (arm1) 0.532 | B (sin STRAT) 0.529 | 59704742 (sin STRAT + sin VT) 0.483
"""
A, B, BV = 0.532, 0.529, 0.483
SD = 0.024

print("A) el mismo contraste, medido de las dos maneras")
filas = [
    ("sin STRAT  frente a arm1", +0.0335, B - A,  "2-0 cabezas en las 74"),
    ("sin VT encima de B      ",  0.0000, BV - B, "CERO moleculas movidas en las 74"),
    ("las dos juntas vs arm1  ", +0.0335, BV - A, "suma, por no aditividad"),
]
for nombre, panel, pub, nota in filas:
    print(f"   {nombre}  panel {panel:+.4f}   publico {pub:+.4f}   error {pub-panel:+.4f}"
          f"   z {(pub-panel)/SD:+.2f}   [{nota}]")

print()
print("B) de donde viene el desastre del 0.483")
print(f"   total frente a A        : {BV-A:+.4f}")
print(f"   atribuible a sin STRAT  : {B-A:+.4f}  ({100*(B-A)/(BV-A):.0f} %)")
print(f"   atribuible a quitar VT  : {BV-B:+.4f}  ({100*(BV-B)/(BV-A):.0f} %)")
print("   -> B NO contiene la parte que hunde el envio. El desastre es de la capa VT.")

print()
print("C) que clase de falla es cada una")
print("   sin STRAT : el panel dice +0.0335, el publico dice -0.003 -> SOBREESTIMACION de una ganancia")
print("   quitar VT : el panel dice 0.0000 con CERO moleculas movidas, el publico dice -0.046")
print("               -> no es inversion de signo: es CEGUERA a un efecto real y grande")
print(f"               {abs(BV-B)/SD:.1f} sd de ruido publico, con el panel viendo literalmente nada")
