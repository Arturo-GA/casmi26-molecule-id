"""Ronda 95 - que se puede y que no se puede medir con 45 consultas."""
import math
def ci(sd_mol, n): return 1.96*sd_mol/math.sqrt(n)

print("A) medir un DELTA entre dos variantes, con 45 consultas pareadas")
print("   sd por molecula de la diferencia depende de la densidad del contraste:")
for p, d in [(0.056, 0.5), (0.10, 0.5), (0.26, 0.6)]:
    sd_mol = math.sqrt(p*d*d)
    print(f"      densidad {100*p:5.1f} %, |d| {d:.2f} -> sd/molecula {sd_mol:.3f}"
          f" -> IC95 del delta en 45: +-{ci(sd_mol,45):.4f}")
print("   Los deltas que discutimos (C-B +0.010, B-A +0.019) quedan MUY dentro del ruido.")
print("   Para detectar +0.020 con densidad 10 % harian falta",
      f"{int((1.96*math.sqrt(0.10*0.25)/0.020)**2)} consultas.")

print()
print("B) medir el MRR ABSOLUTO en la celda correcta (planta+timsTOF+no memorizada)")
sd_rr = 0.40   # sd tipica del reciprocal rank por molecula
print(f"   con sd/molecula {sd_rr:.2f}: IC95 en 45 = +-{ci(sd_rr,45):.3f}")
print(f"   nuestro panel limpio da 0.441 y el publico 0.532; la diferencia es 0.091,")
print(f"   justo del orden del IC. Con 45 se distingue a duras penas, no de forma concluyente.")
for n in (45, 100, 200):
    print(f"      n={n:3d} -> IC95 +-{ci(sd_rr,n):.3f}")

print()
print("C) para que SI alcanza con 45")
print("   - comprobar que el pipeline CORRE sobre timsTOF Pro 2 real sin romperse")
print("   - contar cuantas de las 45 caen en la ventana de 10 ppm y cuantas en el catalogo")
print("     (cobertura, que es un conteo y no una media: con 45 ya es informativo)")
print("   - detectar un fallo GRANDE y especifico del taxon vegetal (>= 0.09)")
