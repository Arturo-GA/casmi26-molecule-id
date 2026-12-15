# Perfil estimado del test privado de CASMI 2026 (9-dic-2026)

Objetivo: que el panel de validación se parezca al test privado, para elegir envíos finales que aguanten el shakeup. Los pesos listos para usar están en [perfil_test_privado_pesos.json](perfil_test_privado_pesos.json). Cada dato lleva su etiqueta: **[dato]** (fuente verificable) o **[inferencia]** (razonamiento propio o de otros participantes).

## 1. Lo que se sabe del test
- **[dato]** Unas 400 moléculas y ~1.500–2.500 espectros, todos de Bruker timsTOF. Masa neutra de 157 a 1.159 Da (mediana 348). 10 aductos. Entre 1 y 16 espectros por molécula (mediana 3). Fuentes: página de datos y [nota de prensa](https://www.businesswire.com/news/home/20260915334355/en/Enveda-Is-Launching-the-Next-AlphaFold-Contest.-This-Time-to-Solve-the-Structures-of-90-of-Biological-Molecules-That-No-One-Can-Identify.).
- **[dato]** Las moléculas salieron de las plataformas de aislamiento y perfilado que Enveda usa para descubrir fármacos. Son "naturales reales o potenciales y sus análogos", e incluyen compuestos "nunca aislados ni caracterizados". Ningún espectro estaba publicado.
- **[dato]** El público es el 31 % del test y el privado el 69 %. Ambos contienen las tres clases ([755039](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/755039)). El anfitrión no dará proporciones y espera que haya "suficientes estructuras nuevas" ([745758](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745758)).
- **[dato]** La clase 3 no está en PubChem ni en COCONUT y solo se alcanza generando estructuras. Las clases solo sirven para el análisis posterior y no afectan la nota ([761105](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761105), [761952](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/761952)).
- **[dato]** Enveda trabaja sobre todo con fitoquímicos de plantas medicinales y usa timsTOF Pro 2 con TIMS (caso de cliente de Bruker; artículo de LCGC). El test no trae CCS.
- **[dato]** Las series que Enveda patenta son análogos de withaferina A (withanólido, esteroide-lactona), isoandrografólido (diterpeno lábdano) y nootkatona (sesquiterpeno). Las tres son terpenoides ([lista de patentes](https://insights.greyb.com/enveda-therapeutics-patents/)).
- **[dato]** `enveda-np-examples` (250 moléculas, mismo instrumento y pipeline) es la muestra más parecida. Pero sus 250 estructuras tienen espectros en otras bibliotecas, así que todas son de clase 1. Sirve para la química y la adquisición, no para estimar la novedad.

## 2. Estimaciones por eje

| Eje | Valor para el panel | Etiqueta | Base |
|---|---|---|---|
| Novedad (clase 1 / 2 / 3) | **28 / 20 / 52** como escenario base; 16 / 45 / 39 como alternativa; 15 / 25 / 60 como estrés | inferencia | 28/20/52: welshonionman ajustó con varios envíos al LB ([748524](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748524)). El estrés es propio: privado más cargado de clase 3 |
| Moléculas solo en PubChem (sin COCONUT) | casi ninguna | inferencia | En 748524, insertar candidatas de PubChem bajó el LB |
| Polaridad por molécula | solo positivo 45 %, ambas 39 %, solo negativo 16 % | dato (ejemplos) | 98 de 250 tienen ambas; el 16 % de solo negativo viene del hilo de experimentos |
| Aducto por consulta | [M+H]+ 40 %, [M-H]- 24 %, [M+Na]+ 12 %, formiato 8 %, [M+NH4]+ 7 %, resto 9 % | dato (ejemplos) | 519 consultas molécula-aducto |
| Vía química | shikimato/fenilpropanoide 25 %, alcaloide 24 %, terpenoide 16 %, policétido 7 %, otros 10 %, sin vía 18 % | dato (ejemplos) | NPClassifier de los 250 |
| Vía química, ajuste para el privado | terpenoide 25 %, alcaloide 20 %, shikimato 22 % | inferencia | Los terpenoides son la familia más frecuente entre productos naturales nuevos, y las tres series patentadas por Enveda son terpenoides |
| Masa | 157–1.159 Da, mediana ~350 | dato | Rypar (mediana 450) está desplazado; reponderar |
| Espectros por molécula | mediana 3 (1–16) | dato | Los ejemplos tienen 4; submuestrear |
| Estructura del test | ~25 % en series de congéneres de un mismo extracto | inferencia | Viene de aislamiento; Rypar mostró series (38 de 43 con hermana). Exp86 encontró hermanas en 105 de 294 consultas de panel |

## 3. Qué cambia para elegir los envíos finales
1. **[inferencia]** Si el privado tiene ≥50 % de clase 3, la mitad del test vale casi 0 para todos. El puntaje privado lo decidirán las clases 1 y 2 más unos pocos rescates de clase 3. Una capa que **pierde primeros puestos en clase 1** (líder de biblioteca) es lo más peligroso, porque esos son los puntos "seguros". La protección por similitud de biblioteca ≥0,8 de Exp53/Exp64 va en la dirección correcta.
2. **[inferencia]** El público (~125 moléculas) puede tener una mezcla de clases distinta del privado. Una capa que solo gana en clase 2 puede subir el público y no el privado, o al revés.
3. **Regla práctica:** recalcular el ΔMRR de cada candidato final por estrato (clase × vía × polaridad) y combinar con los pesos del JSON en los escenarios base y estrés. Elegir el candidato que no pierde en ninguno de los dos y cuyo IC por esqueleto, en el estrato de clase 1, no sea negativo.

## 4. Límites
- Las proporciones por clase son ajustes al tablero hechos por otros participantes con ~125 moléculas. Tienen un error de ±10 puntos o más.
- La vía química del privado se infiere de los ejemplos públicos. Enveda pudo elegir los ejemplos para que se parecieran al test, o justo para que no.
- No hay forma de medir el privado sin gastar envíos.
