# B' = no STRAT + MASS-TOP8 + Codex's popularity+fragment cell.
# Both GPU slots are busy, so this waits for one, pushes, then watches and submits once.
# Hard stop: it will NOT push after 22:30 UTC, because a kernel started later cannot be trusted to
# finish before the 23:59 UTC submission close - a run that ends at 00:05 spends nothing and gains
# nothing, but a half-finished one can still waste the slot another candidate could have used.
$kg   = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\kaggle.exe'
$py   = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe'
$log  = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\submit_bprime.log'
$dir  = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\kernels\bprime'
$out  = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\out_bprime'
$k    = 'jarturo/casmi26-0529-bprime-codex'
$comp = 'enveda-CASMI26-molecule-id-mass-spectra'
$desc = "B' sin STRAT + MT8 + Codex pop+frag"
$ver  = 1   # kernel version to submit; a code submission needs it explicitly
$pushDeadline = [datetime]::new(2026,12,12,22,30,0,[DateTimeKind]::Utc)

function Write-Log($m) {
  "$((Get-Date).ToUniversalTime().ToString('yyyy-MM-dd HH:mm:ss'))Z $m" | Add-Content -Encoding utf8 $log
}

Write-Log "waiting for a free GPU slot to push $k (push deadline 22:30 UTC)"
$pushed = $false
while (-not $pushed) {
  if ([datetime]::UtcNow -gt $pushDeadline) {
    Write-Log 'PUSH DEADLINE PASSED with no free slot; B prime NOT launched'
    exit 2
  }
  $r = (& $kg kernels push -p $dir 2>&1 | Out-String).Trim()
  Write-Log $r
  if ($r -match 'successfully pushed') { $pushed = $true; break }
  Start-Sleep -Seconds 180
}

Write-Log 'pushed; now watching'
while ((Get-Date) -lt (Get-Date).Date.AddDays(1)) {
  $s = (& $kg kernels status $k | Out-String).Trim()
  Write-Log $s
  if ($s -match 'COMPLETE') {
    New-Item -ItemType Directory -Force $out | Out-Null
    & $kg kernels output $k -p $out -q
    $csv = Get-ChildItem $out -Filter submission.csv -Recurse | Sort-Object Length -Descending | Select-Object -First 1
    if (-not $csv) { Write-Log 'COMPLETE but no submission.csv; NOT submitting'; exit 1 }
    $v = (& $py -B -W ignore 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\validar_envio.py' $csv.FullName | Out-String).Trim()
    Write-Log "validation: $v"
    if ($v -notmatch 'OK: safe to submit') { Write-Log 'validation failed; NOT submitting'; exit 1 }
    if ([datetime]::UtcNow -gt [datetime]::new(2026,12,12,23,50,0,[DateTimeKind]::Utc)) {
      Write-Log 'finished too late to submit safely today; NOT submitting'; exit 3
    }
    # CORRECTED 2026-12-13: uploading the file is REFUSED by this competition - the API answers
    # "This competition only accepts Submissions from Notebooks". A code submission names the kernel
    # and its version, and -f is then just the NAME of the output file, not a local path. Verified by
    # submitting C this way: ref 59780274.
    & $kg competitions submit -c $comp -k $k -v $ver -f submission.csv -m $desc
    Write-Log "SUBMITTED B prime"
    exit 0
  }
  if ($s -match 'ERROR|CANCEL') { Write-Log 'kernel failed or cancelled; nothing submitted'; exit 1 }
  Start-Sleep -Seconds 240
}
Write-Log 'day ended without submitting'
