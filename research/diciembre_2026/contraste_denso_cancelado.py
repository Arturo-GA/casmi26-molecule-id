"""Ronda 92 - la salida que queda: contraste DENSO con efectos que casi se cancelan.

Panel, incremento 'quitar VT encima de B': +0.00684 limpias / 0.00000 timsTOF / +0.00562 np250.
Esos son NETOS. Un neto ~0 es compatible con dos cosas muy distintas:
   (i) la capa casi no mueve nada  -> densidad baja  -> sd publica pequeña -> -0.046 imposible
   (ii) la capa mueve mucho y los movimientos casi se cancelan -> densidad alta
        -> sd publica grande -> -0.046 es una fluctuacion corriente
"""
import math
N=130
print("sd de la diferencia publica y z del -0.046, segun densidad con |d| tipico 0.4")
for p in (0.02, 0.05, 0.10, 0.20, 0.30, 0.50):
    sd = math.sqrt(p*0.4**2/N)
    print(f"   densidad {100*p:5.1f} %  ->  sd {sd:.4f}  ->  z = {-0.046/sd:+6.2f}")
print()
print("Para que el -0.046 sea una fluctuacion de <= 2 sd hace falta sd >= 0.0230,")
print(f"   es decir densidad >= {100*(0.0230**2*N/0.4**2):.1f} % con |d| 0.4, o {100*(0.0230**2*N/0.6**2):.1f} % con |d| 0.6.")
print()
print("LA PREGUNTA QUE LO DECIDE TODO, y sigue sin respuesta:")
print("   'cero movidas en las 74' -> ¿cero MOLECULAS que difieren, o cero CAMBIOS DE CABEZA?")
print("   cero moleculas  -> densidad baja -> el -0.046 no cabe y queda un misterio real")
print("   cero cabezas    -> la densidad puede ser alta con movimientos de cola que se cancelan")
print("                      -> sd grande -> el -0.046 es ruido corriente y NO hay misterio")
