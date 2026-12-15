"""Ronda 93 - el censo del panel limpio (0 de clase 1) y si rescata el mecanismo de clase 1.

Censo (papers, de exp93/finales_escenario.json): clase2 299, clase3 58, clase1 AUSENTE. 299+58=357.
Definicion: clase 1 = la verdad tiene espectros de referencia en train.parquet.
"""
print("A) el censo, y lo que implica para TODAS nuestras cifras de panel")
print(f"   clase 2: 299 ({100*299/357:.1f} %)   clase 3: 58 ({100*58/357:.1f} %)   clase 1: 0 (0.0 %)")
print("   El test tiene ~16-28 % de clase 1. Luego el panel limpio no puede decir NADA de clase 1,")
print("   y eso afecta a todos los deltas que hemos usado, no solo a VT:")
for nombre, d in [("B - A (limpias)", 0.01881), ("C - B (limpias)", 0.01964), ("C - A (limpias)", 0.03850)]:
    print(f"      {nombre:18s} {d:+.5f}  medido sobre 0 % de clase 1")

print()
print("B) el mecanismo de clase 1 frente a np250, que es clase 1 casi puro")
S = 0.049*130
n1_pub = 0.16*130
d_necesario = S/n1_pub
print(f"   suma de reciprocos a explicar: {S:.2f}")
print(f"   clase 1 del publico al 16 %  : {n1_pub:.1f} moleculas  ->  |d| medio {d_necesario:.3f}")
print(f"   np250 son 250 moleculas de clase 1 (248 de 250 en train).")
print(f"   Si quitar VT costara {d_necesario:.3f} por molecula de clase 1,")
print(f"   en np250 se esperaria un delta de ~{-d_necesario:.3f}.  OBSERVADO: +0.0056.")
print(f"   Discrepancia: factor {abs(d_necesario/0.0056):.0f}.")

print()
print("C) la salida por saturacion, puesta a prueba")
print("   np250 tiene MRR ~0.94 (medicion de la ronda 77, variante C).")
print("   La saturacion limita lo que se puede GANAR, no lo que se puede PERDER:")
print(f"      desde 0.94 hay sitio de sobra para perder {d_necesario:.2f} (quedaria {0.94-d_necesario:.2f}).")
print("   Luego la saturacion NO explica que quitar VT no dane a np250.")
print("   La variante 'en np250 el acierto se encuentra igual por otros canales' es coherente,")
print("   pero no es falsable con lo que tenemos: no la contaria como respaldo.")
