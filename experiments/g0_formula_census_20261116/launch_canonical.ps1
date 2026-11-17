$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$repoRoot = Split-Path -Parent $taskRoot
$taskData = Join-Path $PSScriptRoot 'data'
$prior = Get-Content -LiteralPath (Join-Path $taskData 'PHASE3B_DOWNLOAD.json') -Raw | ConvertFrom-Json
if ($prior.status -ne 'COMPLETE_SELECTED_SMILES_ONLY') { throw 'Complete byte receipt required' }
$historicalCpu = 58.265625
$priorNewCpu = [double]$prior.resources.total_phase_cpu_seconds - $historicalCpu
$packageSummary = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'PORTABLE_PACKAGE_SUMMARY.json') -Raw | ConvertFrom-Json
$fixtureSummary = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'PORTABLE_FIXTURES.json') -Raw | ConvertFrom-Json
$priorNewCpu += [double]$packageSummary.pack_cpu_seconds + [double]$fixtureSummary.fixture_cpu_seconds
if ($priorNewCpu -ne 27.71875) { throw 'Invalid CPU history' }
$selfProcess = [System.Diagnostics.Process]::GetCurrentProcess()
$selfCpuStart = $selfProcess.TotalProcessorTime.TotalSeconds
$receiptPath = Join-Path $taskData 'CANONICAL_LAUNCH_RECEIPT.json'
$readyPath = Join-Path $taskData 'CANONICAL_WORKER_READY.json'
$ackPath = Join-Path $taskData 'CANONICAL_WORKER_ACK.json'
if ((Test-Path -LiteralPath $receiptPath) -or (Test-Path -LiteralPath $readyPath) -or (Test-Path -LiteralPath $ackPath)) { throw 'Preserve prior launch artifacts' }
$pythonPath = Join-Path $repoRoot '.venv\Scripts\python.exe'
$scriptPath = Join-Path $PSScriptRoot 'canonical_census.py'
$started = [DateTimeOffset]::UtcNow
$launchNonce = [Guid]::NewGuid().ToString('N')
$jobProcess = Start-Process -FilePath $pythonPath -ArgumentList @('-B','-X','utf8',('"' + $scriptPath + '"'),$launchNonce) -WorkingDirectory $repoRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $taskData 'canonical_stdout.log') -RedirectStandardError (Join-Path $taskData 'canonical_stderr.log')
$workerProcess = $null
$chosenCpuMask = 0L
try {
    $deadline = [DateTimeOffset]::UtcNow.AddSeconds(15)
    while (-not (Test-Path -LiteralPath $readyPath)) {
        if ($jobProcess.HasExited) { throw 'Interpreter exited before handshake' }
        if ([DateTimeOffset]::UtcNow -gt $deadline) { throw 'Handshake timeout' }
        Start-Sleep -Milliseconds 50
    }
    $ready = Get-Content -LiteralPath $readyPath -Raw | ConvertFrom-Json
    if ($ready.nonce -ne $launchNonce) { throw 'Nonce mismatch' }
    $workerProcess = [System.Diagnostics.Process]::GetProcessById([int]$ready.pid)
    $null = $workerProcess.Handle
    if ($workerProcess.StartTime.ToUniversalTime() -lt $started.UtcDateTime.AddSeconds(-1)) { throw 'Worker predates launch' }
    $workerInfo = Get-CimInstance Win32_Process -Filter ('ProcessId = ' + $workerProcess.Id)
    if (($workerProcess.Id -ne $jobProcess.Id) -and ($workerInfo.ParentProcessId -ne $jobProcess.Id)) { throw 'Worker is not the launched interpreter' }
    $available = $selfProcess.ProcessorAffinity.ToInt64()
    $first = $available -band (-$available)
    $rest = $available -bxor $first
    $second = if ($rest) { $rest -band (-$rest) } else { $first }
    $rest = $rest -band (-bnot $second)
    $chosenCpuMask = if ($rest) { $rest -band (-$rest) } else { $first }
    $workerProcess.ProcessorAffinity = [IntPtr]$chosenCpuMask
    $selfProcess.ProcessorAffinity = [IntPtr]$chosenCpuMask
    @{pid=$workerProcess.Id;nonce=$launchNonce} | ConvertTo-Json -Compress | Set-Content -LiteralPath $ackPath -Encoding ascii
} catch {
    if ($workerProcess -and (-not $workerProcess.HasExited)) { $workerProcess.Kill() }
    if (-not $jobProcess.HasExited) { $jobProcess.Kill() }
    throw
}
$stopReason = $null
$lastWorkerCpu = 0.0
$lastRedirectorCpu = 0.0
$lastSupervisorCpu = 0.0
$peakRss = 0L
while (-not $workerProcess.HasExited) {
    $workerProcess.Refresh()
    if ($workerProcess.HasExited) { break }
    $selfProcess.Refresh()
    $lastWorkerCpu = $workerProcess.TotalProcessorTime.TotalSeconds
    $lastRedirectorCpu = if ($workerProcess.Id -ne $jobProcess.Id) { $jobProcess.TotalProcessorTime.TotalSeconds } else { 0.0 }
    $lastSupervisorCpu = $selfProcess.TotalProcessorTime.TotalSeconds - $selfCpuStart
    $peakRss = [Math]::Max($peakRss,$workerProcess.PeakWorkingSet64)
    $totalNewCpu = $priorNewCpu + $lastWorkerCpu + $lastRedirectorCpu + $lastSupervisorCpu
    if ($totalNewCpu -ge 7190) { $stopReason = 'CPU_WATCHDOG' }
    if ($peakRss -ge 1932735283) { $stopReason = 'RSS_WATCHDOG' }
    if ($stopReason) { $workerProcess.Kill(); break }
    Start-Sleep -Milliseconds 250
}
$jobProcess.WaitForExit()
$selfProcess.Refresh()
$lastSupervisorCpu = $selfProcess.TotalProcessorTime.TotalSeconds - $selfCpuStart
$finalWorkerCpu = $workerProcess.TotalProcessorTime.TotalSeconds
$finalRedirectorCpu = if ($workerProcess.Id -ne $jobProcess.Id) { $jobProcess.TotalProcessorTime.TotalSeconds } else { 0.0 }
$finalNewCpu = $priorNewCpu + $finalWorkerCpu + $finalRedirectorCpu + $lastSupervisorCpu
$receipt = [ordered]@{
    started_utc=$started.ToString('o');finished_utc=[DateTimeOffset]::UtcNow.ToString('o')
    child_exit_code=$jobProcess.ExitCode;stop_reason=$stopReason
    historical_cpu_seconds=$historicalCpu;prior_new_phase_cpu_seconds=$priorNewCpu
    last_observed_worker_cpu_seconds=$lastWorkerCpu;last_observed_redirector_cpu_seconds=$lastRedirectorCpu
    final_worker_cpu_seconds=$finalWorkerCpu;final_redirector_cpu_seconds=$finalRedirectorCpu
    new_phase_cpu_seconds=$finalNewCpu
    supervisor_cpu_seconds=$lastSupervisorCpu
    new_phase_cpu_seconds_lower_bound=($priorNewCpu+$lastWorkerCpu+$lastRedirectorCpu+$lastSupervisorCpu)
    observed_peak_working_set_bytes=$peakRss;watchdog_poll_ms=250
    requested_single_cpu_mask=$chosenCpuMask;launcher_pid=$jobProcess.Id;worker_pid=$workerProcess.Id
    worker_nonce_handshake_verified=$true;cpu_watchdog_stop_threshold_new_phase_seconds=7190
    new_phase_cpu_declared_cap_seconds=7200
    script_sha256=(Get-FileHash -LiteralPath $scriptPath -Algorithm SHA256).Hash.ToLowerInvariant()
    launcher_sha256=(Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
}
$receipt | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding ascii
$public = [ordered]@{
    child_exit_code=$jobProcess.ExitCode;stop_reason=$stopReason
    historical_cpu_seconds=$historicalCpu;prior_new_phase_cpu_seconds=$priorNewCpu
    new_phase_cpu_seconds_lower_bound=$receipt.new_phase_cpu_seconds_lower_bound
    new_phase_cpu_seconds=$finalNewCpu
    supervisor_cpu_seconds=$lastSupervisorCpu
    observed_peak_working_set_bytes=$peakRss;worker_nonce_handshake_verified=$true
    watchdog_poll_ms=250;new_phase_cpu_declared_cap_seconds=7200
    private_receipt_sha256=(Get-FileHash -LiteralPath $receiptPath -Algorithm SHA256).Hash.ToLowerInvariant()
}
$public | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'CANONICAL_LAUNCH_SUMMARY.json') -Encoding ascii
$public | ConvertTo-Json -Compress
if ($stopReason) { exit 2 }
exit $jobProcess.ExitCode
