# Waits for the MT8 kernel's commit run to finish, then submits its output once.
# Writes every step to submit_mt8.log. Submits at most one version; stops on error or timeout.
$kg = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\kaggle.exe'
$slug = 'jarturo/casmi26-0532-mt8'
$log = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp102\submit_mt8.log'
$desc = 'EXP102 MT8: 59637501 (0.532) + MASS-TOP8 tail layer (ranks 2-8 by timsTOF mass band, rank 1 pinned)'
function Write-Log($m) { "$(Get-Date -Format u) $m" | Out-File -Append -Encoding utf8 $log }
Write-Log "watching $slug"
$deadline = (Get-Date).AddHours(5)
while ((Get-Date) -lt $deadline) {
    $s = (& $kg kernels status $slug) -join ' '
    Write-Log $s
    if ($s -match 'COMPLETE') {
        $out = (& $kg competitions submit -c enveda-CASMI26-molecule-id-mass-spectra -k $slug -m $desc) -join ' '
        Write-Log "SUBMIT: $out"
        break
    }
    if ($s -match 'ERROR|CANCEL') { Write-Log 'kernel failed; not submitting'; break }
    Start-Sleep -Seconds 180
}
Write-Log 'watcher done'
