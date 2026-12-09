# Reproducción con el ranking genuino de 0,531

El replay completo de Rypar confirmó cero rescates, cero pérdidas y cero cambios de lista para todas las reglas de Exp05. En CIeaD y Myco, el proceso local `exp03/follow_panel.py` comprueba el hash del ranking y del panel antes de calcular los cambios. Deja `predictions/` y `evaluation.json` en `exp05/against_531/<panel>`. El siguiente bloque permite reproducir el cálculo por panel una vez descargado el CSV íntegro. Las etiquetas solo entran en la evaluación posterior a la congelación. [Resultado en Rypar](against_531/rypar/evaluation.json)

```powershell
$python = 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/.venv/Scripts/python.exe'
$metric = 'exp01/competition_candidate/runtime'
$lotus = 'exp05/data/lotus_structures.parquet'
$panel = 'ciead' # o 'rypar'
$sources = @{
    rypar = @('exp03/panel', 'exp03/base531/results/replay_ranked.csv')
    ciead = @('exp03/panel/ciead', 'exp03/base531/ciead/results/replay_ranked.csv')
}
$panelRoot, $baseline = $sources[$panel]
$blind = "$panelRoot/blind/casmi_blind_panel.parquet"
$labels = "$panelRoot/labels.json"
$pfOut = "exp05/against_531/$panel"
& $python -B -X utf8 exp05/rank.py --panel $panel --queries $blind `
    --diagnostics exp05/full/coverage.jsonl --occurrences $lotus --lotus-structures $lotus `
    --baseline $baseline --metric-tools $metric --out "$pfOut/predictions"
if ($LASTEXITCODE -ne 0) { throw 'Fallo en la aplicación de Exp05' }
& $python -B -X utf8 exp05/evaluate.py --labels $labels --metric-tools $metric `
    --out "$pfOut/evaluation.json" ranked --baseline $baseline `
    --predictions "$pfOut/predictions" --anchors exp05/full/candidate_windows.jsonl
if ($LASTEXITCODE -ne 0) { throw 'Fallo en la evaluación de Exp05' }
& $python -B -X utf8 exp10/evaluate_frozen.py --panel $panel --blind $blind --labels $labels `
    --metric-tools $metric --lotus $lotus --frozen exp10/full --baseline $baseline `
    --out "exp10/evaluation/$panel"
```

En Exp05, `anchored_tail` añade candidatos al final y `anchored_rerank` promueve al puesto 5 el único candidato respaldado por el género entre los diez primeros, si antes ocupaba un puesto inferior. Ambos tienen su permutación correspondiente. En Exp10 los resultados `genus_*` corresponden a KP337 y `anchored_*` al cruce PF1600 + KP337. El informe `against_531.json` de Exp10 añade el resultado frente al ranking íntegro. `standalone.json` conserva la exactitud de las ventanas antes de aplicar ese ranking.
