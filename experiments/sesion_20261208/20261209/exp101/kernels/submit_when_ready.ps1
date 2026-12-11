param([string]$slug, [string]$msg, [int]$MaxMinutes = 300)
# Waits for kernel jarturo/<slug> v1 to COMPLETE, then submits its submission.csv once. Stops on ERROR or timeout.
$k = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\kaggle.exe'
$t0 = Get-Date
while (((Get-Date) - $t0).TotalMinutes -lt $MaxMinutes) {
  $s = "$(& $k kernels status jarturo/$slug 2>&1)"
  "$([DateTime]::UtcNow.ToString('HH:mm')) $s"
  if ($s -match 'COMPLETE') {
    & $k competitions submit enveda-CASMI26-molecule-id-mass-spectra -k jarturo/$slug -v 1 -f submission.csv -m $msg 2>&1
    "SUBMITTED $slug $([DateTime]::UtcNow.ToString('HH:mm'))"; exit 0 }
  if ($s -match 'ERROR|CANCEL') { "FAILED $slug"; exit 1 }
  Start-Sleep 180
}
"TIMEOUT $slug"
