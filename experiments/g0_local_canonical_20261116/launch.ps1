$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$repoRoot = Split-Path -Parent $taskRoot
$taskData = Join-Path $PSScriptRoot 'data'
New-Item -ItemType Directory -Path $taskData -Force | Out-Null
$receiptPath = Join-Path $PSScriptRoot 'LAUNCH_RECEIPT.json'
if (Test-Path -LiteralPath $receiptPath) { throw 'Preserve previous launch receipt' }
$readyPath = Join-Path $taskData 'WORKER_READY.json'
$ackPath = Join-Path $taskData 'WORKER_ACK.json'
if ((Test-Path -LiteralPath $readyPath) -or (Test-Path -LiteralPath $ackPath)) { throw 'Preserve prior worker handshake' }
$pythonPath = Join-Path $repoRoot '.venv\Scripts\python.exe'
$scriptPath = Join-Path $PSScriptRoot 'census.py'
$started = [DateTimeOffset]::UtcNow
$launchNonce = [Guid]::NewGuid().ToString('N')
$jobProcess = Start-Process -FilePath $pythonPath -ArgumentList @('-B', '-X', 'utf8', ('"' + $scriptPath + '"'), $launchNonce) -WorkingDirectory $repoRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $taskData 'stdout.log') -RedirectStandardError (Join-Path $taskData 'stderr.log')
$chosenCpuMask = 0L
$workerProcess = $null
try {
    $handshakeDeadline = [DateTimeOffset]::UtcNow.AddSeconds(10)
    while (-not (Test-Path -LiteralPath $readyPath)) {
        if ($jobProcess.HasExited) { throw 'Interpreter exited before handshake' }
        if ([DateTimeOffset]::UtcNow -gt $handshakeDeadline) { throw 'Worker handshake timeout' }
        Start-Sleep -Milliseconds 50
    }
    $ready = Get-Content -LiteralPath $readyPath -Raw | ConvertFrom-Json
    if ($ready.nonce -ne $launchNonce) { throw 'Worker nonce mismatch' }
    $workerProcess = [System.Diagnostics.Process]::GetProcessById([int]$ready.pid)
    if ($workerProcess.StartTime.ToUniversalTime() -lt $started.UtcDateTime.AddSeconds(-1)) { throw 'Worker predates launch' }
    $workerInfo = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $workerProcess.Id)
    if (($workerProcess.Id -ne $jobProcess.Id) -and ($workerInfo.ParentProcessId -ne $jobProcess.Id)) { throw 'Worker is not the launched interpreter' }
    $allowedCpuMask = [System.Diagnostics.Process]::GetCurrentProcess().ProcessorAffinity.ToInt64()
    $firstCpuMask = $allowedCpuMask -band (-$allowedCpuMask)
    $remainingCpuMask = $allowedCpuMask -bxor $firstCpuMask
    $chosenCpuMask = if ($remainingCpuMask) { $remainingCpuMask -band (-$remainingCpuMask) } else { $firstCpuMask }
    $workerProcess.ProcessorAffinity = [IntPtr]$chosenCpuMask
    @{pid=$workerProcess.Id;nonce=$launchNonce} | ConvertTo-Json -Compress | Set-Content -LiteralPath $ackPath -Encoding ascii
} catch {
    if ($workerProcess -and (-not $workerProcess.HasExited)) { $workerProcess.Kill() }
    if (-not $jobProcess.HasExited) { $jobProcess.Kill() }
    throw
}
$stopReason = $null
$lastCpu = 0.0
$peakRss = 0L
while (-not $workerProcess.HasExited) {
    $workerProcess.Refresh()
    if ($workerProcess.HasExited) { break }
    $lastCpu = $workerProcess.TotalProcessorTime.TotalSeconds
    if ($workerProcess.Id -ne $jobProcess.Id) { $lastCpu += $jobProcess.TotalProcessorTime.TotalSeconds }
    $peakRss = [Math]::Max($peakRss, $workerProcess.PeakWorkingSet64)
    if ($lastCpu -ge 1795) { $stopReason = 'CPU_WATCHDOG' }
    if ($peakRss -ge 1800000000) { $stopReason = 'RSS_WATCHDOG' }
    if ($stopReason) {
        $workerProcess.Kill()
        break
    }
    Start-Sleep -Milliseconds 250
}
$jobProcess.WaitForExit()
$receipt = [ordered]@{
    started_utc = $started.ToString('o')
    finished_utc = [DateTimeOffset]::UtcNow.ToString('o')
    child_exit_code = $jobProcess.ExitCode
    stop_reason = $stopReason
    last_observed_child_total_cpu_seconds = $lastCpu
    observed_peak_working_set_bytes = $peakRss
    watchdog_poll_ms = 250
    requested_single_cpu_mask = $chosenCpuMask
    launcher_pid = $jobProcess.Id
    worker_pid = $workerProcess.Id
    worker_nonce_handshake_verified = $true
    cpu_watchdog_stop_threshold_seconds = 1795
    cpu_declared_cap_seconds = 1800
    script_sha256 = (Get-FileHash -LiteralPath $scriptPath -Algorithm SHA256).Hash.ToLowerInvariant()
    launcher_sha256 = (Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
}
$receipt | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding ascii
$receipt | ConvertTo-Json -Compress
if ($stopReason) { exit 2 }
exit $jobProcess.ExitCode
