"""Ronda 96 - el registro de VT resuelve la ambiguedad, y no por donde yo esperaba.

vt_provenance.json (replay, lineas literales):
   ciead : inserto en 127 de 200 consultas (9 en puesto 1, 118 entre el 2 y el 5)
   myco  : 51/51 procesadas, 0 merge failures, changed 0, los cuatro contadores de insercion en CERO
   rypar : cambio 42 de 43 (y esta lleno a 25, asi que no es saturacion de la lista)
   material: myco recibio 123 espectros de consenso por consulta frente a 82 en ciead
"""
import math
N_PUB = 130
S = 0.046*N_PUB

print("A) la ambiguedad de mi ronda 92 queda resuelta, y mi dicotomia era FALSA")
print("   yo plantee: (i) densidad baja -> el -0.046 no cabe; (ii) cero CABEZAS con densidad alta.")
print("   la realidad es una tercera: densidad CERO en myco, pero por MECANISMO, no por muestreo.")
print("   VT no tuvo candidata que ofrecer en ninguna de las 51. No es un cero estadistico.")
print()
print("B) por tanto el argumento binomial (p <= 3.97 %) era INVALIDO")
print("   suponia que myco es una muestra intercambiable del test. No lo es: la tasa de disparo")
print("   de VT en myco es 0 por construccion, asi que ver 0 no acota la tasa en el test.")
print()
print("C) con la tasa de ciead, el -0.046 deja de ser una anomalia")
for nombre, p in [("ciead (127 de 200)", 127/200), ("rypar (42 de 43)", 42/43), ("mitad", 0.5), ("un cuarto", 0.25)]:
    tocadas = p*N_PUB
    d = S/tocadas
    sd = math.sqrt(p*0.30**2/N_PUB)
    print(f"   {nombre:20s} densidad {100*p:5.1f} % -> {tocadas:5.1f} de 130 tocadas"
          f" -> |d| necesario {d:.3f} -> sd publica {sd:.4f} -> el -0.046 a {0.046/sd:.1f} sd")
print("   Con densidades asi, |d| de 0.07-0.18 basta: movimientos normales, nada extremo.")
print()
print("D) las dos salidas, y las dos dicen lo mismo en la practica")
print("   1. VT dispara en el oculto -> el panel timsTOF es CIEGO POR MECANISMO a esa capa")
print("   2. el -0.046 era ruido -> nunca hubo misterio")
print("   En ambas: myco no puede evaluar VT, y el +0.0102 de C-B en las 74 merece la misma duda")
print("   si el postprocesador de C depende tambien de cobertura de analogos.")
