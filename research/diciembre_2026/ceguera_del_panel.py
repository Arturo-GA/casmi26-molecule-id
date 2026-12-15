"""Ronda 87 - coherencia del dato "VT mueve 12 moleculas en 607" y diagnostico de ceguera.

Si una capa solo mueve m moleculas de un panel de n, el delta de MRR del panel esta acotado
por m/n (cada molecula aporta como mucho 1.0 de reciprocal rank).
"""
print("A) coherencia del +0.025 de quitar VT en las 357 limpias con 'mueve 12 moleculas'")
for m in (12, 13, 20, 30):
    techo = m/357
    print(f"   mueve {m:2d} de 357 -> techo del delta {techo:.4f}"
          f"   para dar +0.0250 hace falta {0.0250/ (m/357):.3f} de RR medio por molecula movida")
print("   El dato 'las mismas 12 moleculas' era sobre las 607 del panel completo.")
print("   Si las 12 estuvieran todas en las 357, +0.025 exige 0.744 de RR medio: extremo pero posible.")
print("   Si alguna cae en np250, el techo baja y el +0.025 ya NO cuadra: hay que confirmarlo.")

print()
print("B) diagnostico de ceguera: cuantas de las 74 timsTOF mueve cada capa")
for capa, movidas, cabezas in [("VT", 0, "0 cabezas"),
                               ("STRAT (B vs A)", None, "2-0 cabezas"),
                               ("postprocesador de C (C vs B)", None, "6-5 cabezas = 11 cambios")]:
    if movidas == 0:
        print(f"   {capa:30s}: 0 de 74  -> el panel es CIEGO a esta capa en el instrumento del test")
    else:
        print(f"   {capa:30s}: >=1 de 74 ({cabezas}) -> el panel SI la observa")
print()
print("C) consecuencia para C")
print("   VT: evidencia de panel con cobertura CERO en el instrumento del test, desastre en publico.")
print("   C : 11 cambios de cabeza en 74 del instrumento del test, +0.0102 medido ahi.")
print("   No es la misma situacion epistemica: la analogia 'C hereda el riesgo de VT' se debilita.")
