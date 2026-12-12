# Watches the no-STRAT + MASS-TOP8 kernel and submits it once, after validating the CSV.
# Independent of the 0.532 + MT8 watcher: this is the second final's candidate, a different submission.
$kg   = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\kaggle.exe'
$log  = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\submit_nostrat.log'
$comp = 'enveda-CASMI26-molecule-id-mass-spectra'
$desc = 'EXP102: sin STRAT (base de 59681180) + MASS-TOP8; panel limpio 357 +0.0156 sobre 59637501'
$k    = 'jarturo/casmi26-0529-nostrat-mt8'
$out  = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\out_nostrat_mt8'
$deadline = (Get-Date).AddHours(10)

function Write-Log($m) {
  "$((Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss'))Z $m" | Add-Content -Encoding utf8 $log
}

Write-Log "watching $k"
while ((Get-Date) -lt $deadline) {
  $s = (& $kg kernels status $k | Out-String).Trim()
  Write-Log $s
  if ($s -match 'COMPLETE') {
    New-Item -ItemType Directory -Force $out | Out-Null
    & $kg kernels output $k -p $out -q
    $csv = Get-ChildItem $out -Filter submission.csv -Recurse | Sort-Object Length -Descending | Select-Object -First 1
    if (-not $csv) { Write-Log 'COMPLETE but no submission.csv; NOT submitting'; exit 1 }
    # A 400-molecule file is CORRECT here: Kaggle recomputes the scored file on the hidden test.
    $py = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe'
    $v = (& $py -B -W ignore 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\validar_envio.py' $csv.FullName | Out-String).Trim()
    Write-Log "validation: $v"
    if ($v -notmatch 'OK: safe to submit') { Write-Log 'validation failed; NOT submitting'; exit 1 }
    & $kg competitions submit -c $comp -f $csv.FullName -m $desc
    Write-Log 'SUBMITTED no-STRAT + MASS-TOP8'
    exit 0
  }
  if ($s -match 'ERROR|CANCEL') { Write-Log 'kernel failed or was cancelled; nothing submitted'; exit 1 }
  Start-Sleep -Seconds 240
}
Write-Log 'deadline reached without submitting'
