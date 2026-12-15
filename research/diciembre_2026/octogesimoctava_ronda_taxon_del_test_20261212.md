# Ronda 88 — El test es vegetal y nuestro único panel con su instrumento es fúngico

Fecha: 12-dic-2026. Encargo del hilo del test oculto: evidencia externa sobre la población del test.

## Dato (fuentes públicas de Enveda)

- Su colección es explícitamente de **origen vegetal**. Seleccionan a partir de una base de
  **38 000 plantas** con usos registrados, ligadas a **12 000 enfermedades y síntomas**.
- Se describen como «la mayor biblioteca de moléculas derivadas de plantas» y afirman que «la
  mayoría» de sus moléculas nunca ha sido estudiada por la ciencia (citan ~0,1 % de la química de
  la naturaleza como estudiada).
- Laboratorios en Boulder (Colorado) y Hyderabad (India); espectrómetros funcionando sin parar.
- **No mencionan hongos en ninguna parte.**

## Inferencia: dos cegueras independientes del panel

Nuestros paneles por taxón:

| Taxón | Paneles | n |
|---|---|---|
| Vegetal | ciead (estándares fitoquímicos) 200, rypar (Morus alba y similares) 43, mfsa (dafnanos de Daphne) 40 | 283 |
| Fúngico | myco 51, mycoext 23 (MycoMSBase del HZI) | 74 |

Y **las 74 listas de timsTOF son exactamente myco + mycoext**. Es decir: el único panel medido con
el instrumento del test es el único del taxón equivocado, y **no hay ni una consulta que sea a la
vez vegetal y timsTOF**, que es la combinación del test.

Junto con la ronda 85, el panel tiene dos huecos independientes:

1. **Clase 1: 0 de 357.** El perfil privado le asigna entre 15 % y 28 %.
2. **Planta ∩ timsTOF: 0 de 357.**

## Caveats

- Que la colección de Enveda sea vegetal sale de su propio material de divulgación, no de las
  reglas ni de una respuesta del anfitrión. El test podría incluir otras fuentes.
- `enveda-np-examples` (np250) es «lo más parecido al test» y de ahí salió, con toda probabilidad,
  el perfil de vías químicas que ya usamos (shikimatos 0,22, terpenoides 0,25, alcaloides 0,20),
  así que la parte química ya estaba contemplada de forma implícita.
- Lo que añade esta ronda es el **eje taxonómico** y la **intersección vacía**, que no había visto
  declarados en ningún documento del proyecto.

## Fuentes

- https://enveda.com/platform/
- https://crazystupidtech.com/2026/02/27/envedas-drugs-from-plants-will-turn-pharma-upside-down/

## Addenda (23:53 UTC) — corrijo la intersección vacía

El hilo del test oculto corrige, con razón: **np250 es planta y timsTOF a la vez**, y son 250
consultas. Es timsTOF y es `enveda-np-examples`, o sea la colección del propio Enveda, así que su
origen vegetal no depende del material de divulgación de la empresa sino de que sean los ejemplos
de la competición. Mi frase «no hay ni una consulta que sea a la vez vegetal y timsTOF» vale para
las 357 limpias, no para el panel completo.

El reencuadre que proponen es mejor que mis «dos cegueras independientes». Son **tres ejes** y
ningún panel acierta los tres:

| Panel | Taxón | Instrumento | Régimen |
|---|---|---|---|
| ciead, rypar, mfsa (283) | planta ✓ | QTOF/Orbitrap ✗ | no memorizada ✓ |
| myco, mycoext (74) | hongo ✗ | timsTOF ✓ | no memorizada ✓ |
| np250 (250) | planta ✓ | timsTOF ✓ | memorizada ✗ |
| **test** | planta | timsTOF | 16-28 % clase 1 |

Cada medición nuestra sacrifica exactamente un eje, y **no existe ni una consulta que sea planta,
timsTOF y no memorizada a la vez**, que es lo que es el 72-84 % del test.

De ahí sale su regla de lectura, que adopto: un delta merece crédito cuando coincide en las 74
timsTOF **y** en np250, porque entonces no depende del eje que cada panel falla. Aplicado a C − B:
+0,0102 en las 74 y −0,0023 en np250, o sea discrepan.

La ronda 89 ataca justamente la celda vacía de esa tabla.
