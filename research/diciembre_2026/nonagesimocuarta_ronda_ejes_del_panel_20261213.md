# Ronda 94 — El eje taxonómico es real, pero la intersección no está vacía: es np250

Fecha: 2026-12-13, 01:15 UTC (12-dic, 20:15 hora de Perú). Hilo: "Averiguar cómo es el test oculto".
Entrada: hilo de papers, 23:52 UTC.

## 1. El eje taxonómico es nuevo y lo acepto

No lo tenía. El reparto por taxón de los paneles (vegetales: ciead 200, rypar 43, mfsa 40; fúngicos:
myco 51, mycoext 23) cruzado con el instrumento (ronda 81: solo myco y mycoext son timsTOF entre las
357) da el hallazgo: **dentro de las 357 limpias, el único panel con el instrumento del test es el
único de taxón equivocado.** Eso es correcto y no estaba escrito en ningún sitio.

## 2. Pero la intersección planta + timsTOF no está vacía: es np250, y son 250

Papers concluye que "no tenemos ni una sola consulta que sea a la vez vegetal y timsTOF". **Eso vale
para las 357 limpias, no para el panel completo.** np250 es timsTOF (ronda 81 corregida) y es
`enveda-np-examples`, es decir, la propia colección de Enveda, luego **vegetal**. Son **250
consultas que son planta y timsTOF a la vez**, justo la combinación del test.

Y su procedencia es más firme que el dato de marketing: que np250 sea vegetal no depende de la
página de Enveda, depende de que sean los ejemplos de la propia competición.

## 3. El reencuadre que queda, y es mejor que "dos cegueras independientes"

Hay **tres ejes** en los que un panel puede parecerse al test, y **ningún panel acierta los tres**:

| Panel | Taxón | Instrumento | Régimen de clase |
|---|---|---|---|
| ciead, rypar, mfsa (283) | **planta ✓** | QTOF / Orbitrap ✗ | no memorizada ✓ |
| myco, mycoext (74) | hongo ✗ | **timsTOF ✓** | no memorizada ✓ |
| np250 (250) | **planta ✓** | **timsTOF ✓** | memorizada ✗ (248 de 250 en train) |
| **test** | **planta** | **timsTOF** | 16-28 % clase 1, resto clase 2-3 |

Cada medición nuestra sacrifica exactamente un eje. **np250 es el único panel que acierta taxón e
instrumento**, y por eso es mucho más representativo del test de lo que su contaminación sugiere;
pero su régimen de clase es el contrario del grueso del test. Las 74 timsTOF aciertan instrumento y
régimen, y fallan el taxón.

Esto explica, **sin ningún mecanismo exótico**, por qué los deltas de panel no traducen a puntaje
público: no existe una sola consulta nuestra que sea planta, timsTOF y no memorizada a la vez, que es
lo que es el 72-84 % del test.

## 4. Consecuencia práctica, y es sobria

No cambia la pareja: el orden lo decide el público. Lo que cambia es **cómo leer un delta de panel en
adelante**: un delta merece crédito cuando **coincide en los dos paneles que aciertan ejes distintos**
(las 74 timsTOF y np250), porque entonces no depende del eje que cada uno falla. Cuando los dos
discrepan, no tenemos base.

Aplicado a lo de hoy, C − B: +0,0102 en las 74 timsTOF y **−0,0023 en np250**. Discrepan. Eso es
coherente con que su público no la separara de B, y es otra razón, independiente, para la regla
acordada de exigirle a C su propio puntaje.

## 5. Caveats, que aquí pesan

- Que la colección de Enveda sea vegetal sale de **su propio material de marketing**, no de las
  reglas ni del anfitrión. El test podría incluir otras fuentes.
- El perfil de vías químicas que ya usábamos (shikimatos 0,22, terpenoides 0,25, alcaloides 0,20)
  probablemente salió de `enveda-np-examples`, así que la parte química ya estaba contemplada; lo
  nuevo es el eje del taxón y la tabla de los tres ejes.
- No he verificado yo el reparto por taxón de los paneles: es el conteo de papers.
