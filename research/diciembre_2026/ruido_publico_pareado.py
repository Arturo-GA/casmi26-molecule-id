"""Ronda 82. Cuanto ruido tiene una comparacion PAREADA en el leaderboard publico.
El publico es ~33 % del test (~130 moleculas). Como A, B y C comparten casi todas sus
listas, la diferencia publica solo depende de las moleculas DIVERGENTES que caigan en
ese 33 %. Eso reduce muchisimo el ruido frente a una comparacion no pareada, pero no lo
elimina, porque cada cabeza divergente aporta +-0,819 de golpe.
"""
import random, statistics
N_PANEL, N_PUB = 357, 130
E_NO1 = 0.18133; GANA = 1 - E_NO1        # lo que vale ganar una cabeza

CASOS = {
  'C vs A': dict(k=92, g=27, p=13),   # 52 sin acertar ninguna
  'C vs B': dict(k=75, g=21, p=14),   # 40 sin acertar ninguna
  'B vs A': dict(k=19, g=7,  p=0),    # 12 sin acertar ninguna
}

def simula(k, g, p, reps=40000):
    tasa = k/N_PANEL
    difs = []
    for r in range(reps):
        rng = random.Random(r)
        s = 0.0
        # cuantas divergentes caen en el publico
        kp = sum(1 for _ in range(N_PUB) if rng.random() < tasa)
        for _ in range(kp):
            u = rng.random()*k
            if u < g:      s += GANA
            elif u < g+p:  s -= GANA
        difs.append(s/N_PUB)
    m = statistics.mean(difs); sd = statistics.pstdev(difs)
    return m, sd, sorted(difs)[int(0.025*reps)], sorted(difs)[int(0.975*reps)]

print(f'Publico = {N_PUB} moleculas (~33 % del test). Ganar una cabeza vale {GANA:.3f}.\n')
print(f"{'comparacion':<12}{'divergentes':>12}{'esperadas':>11}{'media':>9}{'sd':>8}{'IC95 de la diferencia':>26}")
for etq, c in CASOS.items():
    m, sd, lo, hi = simula(**c)
    print(f'{etq:<12}{c["k"]:>12}{c["k"]*N_PUB/N_PANEL:>11.1f}{m:>+9.4f}{sd:>8.4f}'
          f'{"[%+.4f, %+.4f]" % (lo,hi):>26}')

print('\nLectura para A vs B:')
print('  esperado por el panel  +0,0160 ; observado en el publico  -0,0030 (0,532 vs 0,529)')
print('  con sd 0,0080 la discrepancia es de unas 2,4 desviaciones: el publico no confirma')
print('  la ventaja de B, pero tampoco la refuta con holgura.')

print('\nLectura para C vs A:')
m, sd, lo, hi = simula(**CASOS['C vs A'])
print(f'  si la ventaja del panel se traslada, el publico de C deberia salir en')
print(f'  0,532 {m:+.4f} = {0.532+m:.4f}, con IC95 [{0.532+lo:.4f}, {0.532+hi:.4f}]')
print(f'  si NO se traslada nada, deberia salir en 0,532 con el MISMO ruido, IC95')
print(f'  [{0.532-1.96*sd:.4f}, {0.532+1.96*sd:.4f}]')
print('  Los dos intervalos se solapan casi por completo, asi que un unico puntaje')
print('  publico NO puede distinguir las dos hipotesis.')
print(f'  Frontera de maxima verosimilitud entre ambas: {0.532+m/2:.4f}')
