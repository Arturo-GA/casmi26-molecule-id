"""Ronda 90 - la hipotesis de libreria resuelve la paradoja binomial, y hace una prediccion fuerte.

Papel de papers: el publico exige que VT toque >= 4.60 % de las moleculas, y ver 0 de 74 acota
p <= 3.97 %. Contradiccion, salvo en el borde.

Pero ese argumento supone que VT toca moleculas AL AZAR respecto del panel. Si VT protege
aciertos de libreria (clase 1), entonces:
   - en las 74 limpias timsTOF (CERO en train, por construccion) p = 0 exacto, no por azar
   - en el publico, p = la fraccion de clase 1
La paradoja desaparece: no es que el panel tuviera mala suerte, es que no contiene el regimen.
"""
suma = 0.046*130
print(f"suma |d| que exige el publico: {suma:.2f}")
print()
print("si VT actua solo sobre clase 1, |d| medio por molecula de clase 1:")
for f1 in (0.16, 0.20, 0.26, 0.33, 0.45):
    m = f1*130
    print(f"   f1={f1:.2f} -> {m:5.1f} moleculas de clase 1 -> |d| medio {suma/m:.3f}")
print()
print("comparar con el escenario 'al azar' de papers: |d| = 1.00 sobre 6 moleculas.")
print("La hipotesis de libreria necesita movimientos MUCHO mas modestos y por eso es mas creible.")
print()
print("PREDICCION FUERTE para la prueba de np250 (248 de 250 en train):")
print("   si el mecanismo es libreria, en np250 el contraste no debe mover 'algo':")
print("   debe mover CASI TODO, con un delta grande y negativo al quitar VT.")
for f1 in (0.16, 0.26):
    d = suma/(f1*130)
    print(f"   con |d| = {d:.3f}, en np250 (n=250, ~99 % clase 1) se esperaria"
          f" un delta de hasta {d*0.99:.3f} de MRR")
print("   Si np250 mueve poco o nada, la hipotesis de libreria QUEDA DESCARTADA,")
print("   y no bastara con 'la poblacion de Enveda': habria que buscar otra dimension.")
