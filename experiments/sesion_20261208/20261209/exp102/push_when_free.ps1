# Pushes the no-STRAT + MASS-TOP8 kernel as soon as one of the two batch GPU slots frees up.
# Kaggle allows 2 concurrent batch GPU sessions; both are busy right now, so this retries the push
# every 5 minutes for up to 8 hours and exits as soon as it is accepted.
$kg  = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\kaggle.exe'
$dir = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\kernels\nostrat_mt8'
$log = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\push_when_free.log'
$deadline = (Get-Date).AddHours(8)

function Write-Log($m) {
  "$((Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss'))Z $m" | Add-Content -Encoding utf8 $log
}

Write-Log 'waiting for a free batch GPU slot to push casmi26-0529-nostrat-mt8'
while ((Get-Date) -lt $deadline) {
  $out = (& $kg kernels push -p $dir | Out-String).Trim()
  Write-Log $out
  if ($out -match 'successfully pushed') {
    Write-Log 'pushed; the submission watcher must now be told to watch it too'
    exit 0
  }
  Start-Sleep -Seconds 300
}
Write-Log 'gave up: no slot freed within the deadline'
