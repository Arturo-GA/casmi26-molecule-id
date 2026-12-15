"""Ronda 88b - el '12 moleculas movidas' ES coherente con B-arm1, y el +0.025 no cuadra sobre 607."""
print("A) B frente a arm1 en las 357 limpias: 7-0 en cabezas, delta +0.01881")
total_rr = 0.01881*357
de_cabezas = 7*0.819
print(f"   RR total que hay que explicar : {total_rr:.3f}")
print(f"   aportado por 7 cabezas (x.819): {de_cabezas:.3f}")
print(f"   resto para las otras 5 movidas: {total_rr-de_cabezas:.3f}  =  {(total_rr-de_cabezas)/5:.3f} por molecula")
print("   -> perfectamente razonable. El '12' CUADRA con B-arm1. Retiro mi objecion.")

print()
print("B) el mismo '12' frente al +0.025, segun la poblacion sobre la que se midiera")
for n in (357, 607):
    print(f"   sobre {n}: techo con 12 movidas = {12/n:.4f}"
          f"   -> +0.0250 {'CABE (exige 0.744 por molecula, extremo)' if 12/n>0.025 else 'ES IMPOSIBLE'}")
print("   Si el +0.025 se midio sobre las 607, excede el techo absoluto: la cifra no es usable.")

print()
print("C) estimacion limpia de 'quitar VT frente a arm1', por no aditividad")
print("   si VT y STRAT mueven el mismo conjunto y no son aditivas, quitar VT ~ quitar STRAT:")
print("   limpias +0.01881 [+0.00957, +0.02945] ; timsTOF +0.0335 [+0.0088, +0.0661]")
print("   El trio +0.025/+0.010/+0.036 viene de la descripcion del envio, no de medicion propia: apartarlo.")
