"""Ronda 45: cuantos pares unidos por una diferencia de masa aparecen POR AZAR.

Nulo analitico/numerico para ~400 moleculas con masas en 157-1159 Da (mediana 348), tolerancia
10 ppm sobre la masa mayor del par. No usa datos del test: solo su rango y su mediana oficiales.
"""
import random, math, statistics

L = {'hexosa':162.0528,'desoxihexosa':146.0579,'pentosa':132.0423,'glucuronido':176.0321,
     'sulfato':79.9568,'acetilo':42.0106,'metilo':14.0157,'oxigeno':15.9949,'2H':2.0157}
N = 400
PPM = 10e-6
REPS = 2000

# distribucion de masas: lognormal calibrada a mediana 348 y truncada a [157,1159]
MU = math.log(348.0)
SIGMA = 0.55   # da ~157-1159 como cuerpo de la distribucion
def muestra(rng):
    out = []
    while len(out) < N:
        m = rng.lognormvariate(MU, SIGMA)
        if 157.0 <= m <= 1159.0: out.append(m)
    return sorted(out)

print(f'nulo: {N} masas lognormal(mediana 348) truncadas a 157-1159, {REPS} repeticiones, 10 ppm')
print(f'{"diferencia":16s} {"Da":>9s}  {"pares por azar (media)":>22s}  {"p95":>5s}  {"moleculas en algun par":>22s}')
res = {}
for nombre, d in sorted(L.items(), key=lambda x: x[1]):
    pares = []; cubiertas = []
    for r in range(REPS):
        rng = random.Random(r*7919 + int(d*1000))
        ms = muestra(rng)
        n = 0; toc = set()
        j = 0
        for i, a in enumerate(ms):
            objetivo = a + d
            tol = objetivo * PPM
            # ventana
            for k in range(i+1, len(ms)):
                if ms[k] < objetivo - tol: continue
                if ms[k] > objetivo + tol: break
                n += 1; toc.add(i); toc.add(k)
        pares.append(n); cubiertas.append(len(toc))
    pares.sort()
    res[nombre] = statistics.mean(pares)
    print(f'{nombre:16s} {d:9.4f}  {statistics.mean(pares):22.2f}  {pares[int(.95*REPS)]:5d}  {statistics.mean(cubiertas):22.2f}')
print()
print(f'suma de pares por azar sobre las 9 diferencias: {sum(res.values()):.1f}')
