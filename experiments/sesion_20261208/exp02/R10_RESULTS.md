# Resultados del reordenamiento sobre R10

La comparación mantuvo las listas finales del MIDX 0,479 histórico. El ajuste usó 88 consultas de calibración de 56 esqueletos y las tres semillas prefijadas. Las 88 consultas admitieron el control auxiliar de ventana. La evaluación conservó las 384 moléculas GNPS de la confirmación histórica y el orden de la única consulta protegida.

| Puntuación | MRR@25 con fusión 0,20 | Top 1 con fusión 0,20 | MRR@25 directo |
| --- | ---: | ---: | ---: |
| MIDX histórico | 0,42149 | 132/384 | 0,42149 |
| BCE | 0,41912 | 131/384 | 0,09554 |
| Contrastiva con rivales de MIDX | 0,41834 | 131/384 | 0,11421 |
| BCE con control auxiliar de ventana | 0,41930 | 132/384 | 0,10521 |

En el contraste primario, la diferencia entre la contrastiva y BCE fue −0,00078 de MRR@25, con IC95% por esqueleto [−0,00304; +0,00217]. Frente al MIDX original, fue −0,00315 [−0,00553; +0,00019]. Al ordenar directamente, la contrastiva presentó una ventaja pequeña frente a BCE (+0,01867 [0,00021; 0,04643]) y perdió 0,30728 de MRR@25 frente al orden original.

Las listas contenían la respuesta de 251 de 384 moléculas, lo que fija la cota de MRR@25 en 0,65365. Las 133 respuestas ausentes requieren recuperar candidatas adicionales. La decisión para este piloto es conservar el orden histórico sobre estas listas. El ensayo usa entrenamiento pequeño y espectros GNPS, de modo que se limita a este panel y a este reordenador.

La auditoría cotejó los SMILES de las 512 listas con las claves exactas históricas y reprodujo los 384 rangos originales. Una comprobación independiente revisó las 3.072 listas modificadas, incluidas las consultas protegidas, y los 2.304 rangos de confirmación de los modelos.

```powershell
$casmiPython = 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/.venv/Scripts/python.exe'
& $casmiPython -B exp02/rerank_r10.py
```
