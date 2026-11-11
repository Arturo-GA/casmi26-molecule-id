$ErrorActionPreference = 'Stop'
$casmiRoot = 'C:\Kaggle\CASMI 2026'
$casmiRequestPath = Join-Path $casmiRoot 'experiments\shutdown_request_20261105.json'
$casmiStatePath = Join-Path $casmiRoot 'experiments\r63_matched_rivals_pilot\transfer\state.json'
$casmiResultsPath = Join-Path $casmiRoot 'experiments\r63_matched_rivals_pilot\transfer\RESULTS.json'

# Short delivery grace period. Actual shutdown uses /t 0 and never /f.
Start-Sleep -Seconds 25
$casmiRequest = Get-Content -LiteralPath $casmiRequestPath -Raw | ConvertFrom-Json
$casmiState = Get-Content -LiteralPath $casmiStatePath -Raw | ConvertFrom-Json
$casmiHash = (Get-FileHash -LiteralPath $casmiResultsPath -Algorithm SHA256).Hash.ToLowerInvariant()
$casmiWorkers = @(Get-Process -Name python*,kaggle* -ErrorAction SilentlyContinue)
$casmiSafe = ($casmiState.active_process -eq $false) -and ($casmiState.stage -eq 'COMPLETE_AUDITED_FROZEN_TRANSFER') -and ($casmiHash -eq $casmiRequest.results_sha256) -and ($casmiWorkers.Count -eq 0) -and ($casmiRequest.status -eq 'SHUTDOWN_SCHEDULED_AFTER_COMPLETION')

if (-not $casmiSafe) {
    $casmiRequest.status = 'SHUTDOWN_NOT_SENT_FINAL_IDLE_GUARD_FAILED'
    $casmiRequest | Add-Member -NotePropertyName remaining_worker_ids -NotePropertyValue @($casmiWorkers.Id) -Force
    $casmiRequest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $casmiRequestPath -Encoding utf8
    exit 2
}

$casmiRequest.status = 'SHUTDOWN_COMMAND_REQUESTED'
$casmiRequest | Add-Member -NotePropertyName command_utc -NotePropertyValue ([DateTime]::UtcNow.ToString('o')) -Force
$casmiRequest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $casmiRequestPath -Encoding utf8
& "$env:WINDIR\System32\shutdown.exe" /s /t 0
$casmiExit = $LASTEXITCODE
$casmiRequest | Add-Member -NotePropertyName command_exit_code -NotePropertyValue $casmiExit -Force
$casmiRequest.status = if ($casmiExit -eq 0) { 'SHUTDOWN_COMMAND_ACCEPTED' } else { 'SHUTDOWN_COMMAND_FAILED' }
$casmiRequest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $casmiRequestPath -Encoding utf8
exit $casmiExit
