"""Ronda 84 - dos cuentas sobre la propuesta conjunta de experimentos.

A) La ponderacion del agregado timsTOF.
   Experimentos pondera por n: (74*0.0102 + 250*(-0.0023))/324 = +0.0006.
   Pero los dos subpaneles NO miden el mismo regimen: 248 de las 250 de np250 estan en train
   (busqueda en libreria, clase 1) y NINGUNA de las 357 limpias lo esta (clase 2-3).
   Ponderar por n da a np250 el 77 % del peso, es decir, supone un test que es 77 % clase 1.
   Nuestra propia estimacion de mezcla (ronda 76 y sondeo del tablero) pone la clase 1 en 16-26 %.

B) El filtro "C solo si su publico >= el de B (0.529)".
   Con la diferencia verdadera C-B desconocida y el ruido publico pareado sd 0.024,
   se compara el arrepentimiento esperado de tres politicas.
"""
import math, random

def phi(z): return math.exp(-0.5*z*z)/math.sqrt(2*math.pi)
def Phi(z): return 0.5*(1+math.erf(z/math.sqrt(2)))

d_clean, d_np = 0.0102, -0.0023
print("A) agregado timsTOF segun el peso que se da a la clase 1")
print(f"   por n del panel (w1=250/324=0.772) : {(74*d_clean+250*d_np)/324:+.5f}  <- propuesta de experimentos")
for w1 in (0.16, 0.20, 0.26, 0.40, 0.50):
    print(f"   por mezcla de clases  (w1={w1:.2f})    : {w1*d_np + (1-w1)*d_clean:+.5f}")

# B) politicas
SD_PUB = 0.024          # ruido pareado del publico, ronda 82
SE_PANEL = 0.0244       # error del panel sobre C-B en timsTOF limpias
random.seed(0)
N = 400000

for mu in (0.0006, 0.0070, 0.0082):
    reg_C = reg_B = reg_F = 0.0
    for _ in range(N):
        true = random.gauss(mu, SE_PANEL)        # diferencia verdadera C-B en el privado
        pub  = true + random.gauss(0, SD_PUB)    # lo que vemos en el publico
        mejor = max(true, 0.0)                   # 0 = B como referencia
        reg_C += mejor - true                    # politica: siempre C
        reg_B += mejor - 0.0                     # politica: siempre B
        elige_C = pub >= 0.0
        reg_F += mejor - (true if elige_C else 0.0)   # politica: C solo si publico >= B
    print()
    print(f"B) media verdadera C-B = {mu:+.4f}   (arrepentimiento esperado en MRR)")
    print(f"   siempre C                      : {reg_C/N:+.5f}")
    print(f"   siempre B                      : {reg_B/N:+.5f}")
    print(f"   C solo si publico >= el de B   : {reg_F/N:+.5f}")

# C) umbral optimo del filtro: elegir C cuando la media posterior de C-B es positiva.
#    posterior = (mu*sd^2 + pub*se^2)/(se^2+sd^2) > 0  ->  pub > -mu*sd^2/se^2
print()
print("C) umbral optimo del filtro, en puntos de MRR por debajo del publico de B (0.529)")
for mu in (0.0006, 0.0070, 0.0082):
    corte = -mu * SD_PUB**2 / SE_PANEL**2
    reg_opt = 0.0
    random.seed(1)
    for _ in range(N):
        true = random.gauss(mu, SE_PANEL)
        pub  = true + random.gauss(0, SD_PUB)
        mejor = max(true, 0.0)
        reg_opt += mejor - (true if pub >= corte else 0.0)
    print(f"   media {mu:+.4f} -> corte {corte:+.5f} (publico de C >= {0.529+corte:.4f})"
          f"  arrepentimiento {reg_opt/N:+.5f}")
