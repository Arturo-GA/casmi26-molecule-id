# Watches the GPU and CPU twins of the MT8 kernel and submits whichever COMPLETEs first, once only.
# The other is recorded as deliberately not submitted. Aborts a kernel from the watch list on ERROR/CANCEL.
$kg   = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\kaggle.exe'
$log  = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\submit_first.log'
$comp = 'enveda-CASMI26-molecule-id-mass-spectra'
$desc = 'EXP102 MT8: 59637501 (0.532) + MASS-TOP8 tail layer (ranks 2-8 by timsTOF mass band, rank 1 pinned)'
$watch = @('jarturo/casmi26-0532-mt8-p100', 'jarturo/casmi26-0532-mt8')
$deadline = (Get-Date).AddHours(8)

function Write-Log($m) {
  "$((Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss'))Z $m" | Add-Content -Encoding utf8 $log
}

Write-Log "watching: $($watch -join ', ')"
while ((Get-Date) -lt $deadline -and $watch.Count -gt 0) {
  foreach ($k in @($watch)) {
    $s = (& $kg kernels status $k | Out-String).Trim()
    Write-Log "$k -> $s"
    if ($s -match 'COMPLETE') {
      $out = "C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\out_$($k.Split('/')[-1])"
      New-Item -ItemType Directory -Force $out | Out-Null
      & $kg kernels output $k -p $out
      $csv = Get-ChildItem $out -Filter submission.csv -Recurse | Select-Object -First 1
      if (-not $csv) { Write-Log "$k COMPLETE but no submission.csv in its output; dropping it"; $watch = @($watch | Where-Object { $_ -ne $k }); continue }
      # A 400-molecule file is CORRECT here: Kaggle recomputes the scored file on the hidden test.
      $py = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe'
      $v = (& $py -B -W ignore 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\validar_envio.py' $csv.FullName | Out-String).Trim()
      Write-Log "$k validation: $v"
      if ($v -notmatch 'OK: safe to submit') { Write-Log "$k validation failed; NOT submitting"; $watch = @($watch | Where-Object { $_ -ne $k }); continue }
      & $kg competitions submit -c $comp -f $csv.FullName -m $desc
      Write-Log "SUBMITTED $k ; the other twin is deliberately NOT submitted"
      exit 0
    }
    if ($s -match 'ERROR|CANCEL') {
      Write-Log "$k failed; dropping it from the watch list"
      $watch = @($watch | Where-Object { $_ -ne $k })
    }
  }
  if ($watch.Count -eq 0) { break }
  Start-Sleep -Seconds 240
}
Write-Log 'finished without submitting (deadline reached or both kernels failed)'
