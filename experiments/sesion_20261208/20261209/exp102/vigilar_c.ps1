# Watch the two queued kernels. Survives a DNS blip: a failed status call is retried, not fatal.
$kg = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\kaggle.exe'
for ($i = 0; $i -lt 95; $i++) {
    $t = (Get-Date).ToUniversalTime().ToString('HH:mm')
    $c = 'sin respuesta'
    try { $c = (& $kg kernels status jarturo/casmi26-0532-cartera-c 2>$null) -join ' ' } catch {}
    $v = 'sin respuesta'
    try { $v = (& $kg kernels status jarturo/casmi26-neg-blind-measure 2>$null) -join ' ' } catch {}
    "$t | C: $c | v6: $v"
    if ($c -match 'COMPLETE|ERROR|CANCEL') { "C termino a las $t UTC"; break }
    Start-Sleep -Seconds 60
}
