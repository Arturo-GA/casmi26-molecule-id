$ErrorActionPreference='Stop'
$repoRoot=Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$taskData=Join-Path $PSScriptRoot 'data'
$readyPath=Join-Path $taskData 'RESUME_02_WORKER_READY.json'
$ackPath=Join-Path $taskData 'RESUME_02_WORKER_ACK.json'
$receiptPath=Join-Path $taskData 'RESUME_02_LAUNCH_RECEIPT.json'
$summaryPath=Join-Path $PSScriptRoot 'RESUME_02_LAUNCH_SUMMARY.json'
$pausePath=Join-Path $taskData 'RESUME_02_PAUSE_REQUEST.json'
foreach ($path in @($readyPath,$ackPath,$receiptPath,$summaryPath,$pausePath)) { if(Test-Path -LiteralPath $path){throw 'Preserve previous resume02 attempt'} }
$activeB6Workers=@(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object {$_.CommandLine -match 'g0_supplement_canonical_20261116[\\/](curate|resume_01|resume_02)\.py'})
if($activeB6Workers.Count){throw 'An earlier B6 worker is active'}
$selfProcess=[System.Diagnostics.Process]::GetCurrentProcess()
$selfCpuStart=$selfProcess.TotalProcessorTime.TotalSeconds
$allowed=$selfProcess.ProcessorAffinity.ToInt64() -band (-bnot 4L)
if(-not $allowed){throw 'No CPU available outside B5 mask4'}
$chosenCpuMask=$allowed -band (-$allowed)
$selfProcess.ProcessorAffinity=[IntPtr]$chosenCpuMask
$pythonPath=Join-Path $repoRoot '.venv\Scripts\python.exe'
$scriptPath=Join-Path $PSScriptRoot 'resume_02.py'
$started=[DateTimeOffset]::UtcNow
$nonce=[Guid]::NewGuid().ToString('N')
$jobProcess=Start-Process -FilePath $pythonPath -ArgumentList @('-B','-X','utf8',('"'+$scriptPath+'"'),$nonce) -WorkingDirectory $repoRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $taskData 'resume02_stdout.log') -RedirectStandardError (Join-Path $taskData 'resume02_stderr.log')
$workerProcess=$null
try{
    $deadline=[DateTimeOffset]::UtcNow.AddSeconds(15)
    while(-not(Test-Path -LiteralPath $readyPath)){
        if($jobProcess.HasExited){throw 'Interpreter exited before handshake'}
        if([DateTimeOffset]::UtcNow -gt $deadline){throw 'Worker handshake timeout'}
        Start-Sleep -Milliseconds 50
    }
    $ready=Get-Content -LiteralPath $readyPath -Raw | ConvertFrom-Json
    if($ready.nonce -ne $nonce){throw 'Worker nonce mismatch'}
    $workerProcess=[System.Diagnostics.Process]::GetProcessById([int]$ready.pid)
    $null=$workerProcess.Handle
    if($workerProcess.StartTime.ToUniversalTime() -lt $started.UtcDateTime.AddSeconds(-1)){throw 'Worker predates launch'}
    $workerInfo=Get-CimInstance Win32_Process -Filter ('ProcessId = '+$workerProcess.Id)
    if(($workerProcess.Id -ne $jobProcess.Id) -and ($workerInfo.ParentProcessId -ne $jobProcess.Id)){throw 'Unexpected worker parent'}
    $workerProcess.ProcessorAffinity=[IntPtr]$chosenCpuMask
    @{pid=$workerProcess.Id;nonce=$nonce} | ConvertTo-Json -Compress | Set-Content -LiteralPath $ackPath -Encoding ascii
    @{started_utc=$started.ToString('o');worker_pid=$workerProcess.Id;redirector_pid=$jobProcess.Id;mask=$chosenCpuMask;handshake_verified=$true} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskData 'RESUME_02_LIVE_PROCESS.json') -Encoding ascii
}catch{
    if($workerProcess -and (-not $workerProcess.HasExited)){$workerProcess.Kill()}
    if(-not $jobProcess.HasExited){$jobProcess.Kill()}
    throw
}
$stopReason=$null;$lastWorkerCpu=0.;$lastRedirectorCpu=0.;$peakRss=0L
while(-not $workerProcess.HasExited){
    $workerProcess.Refresh();if($workerProcess.HasExited){break}
    $selfProcess.Refresh()
    $lastWorkerCpu=$workerProcess.TotalProcessorTime.TotalSeconds
    $lastRedirectorCpu=if($workerProcess.Id -ne $jobProcess.Id){$jobProcess.TotalProcessorTime.TotalSeconds}else{0.}
    $supervisorCpu=$selfProcess.TotalProcessorTime.TotalSeconds-$selfCpuStart
    $peakRss=[Math]::Max($peakRss,$workerProcess.PeakWorkingSet64)
    if(($lastWorkerCpu+$lastRedirectorCpu+$supervisorCpu) -ge 2990){$stopReason='CPU_WATCHDOG'}
    if($peakRss -ge 536870912){$stopReason='RSS_WATCHDOG'}
    if($stopReason){$workerProcess.Kill();break}
    Start-Sleep -Milliseconds 250
}
$jobProcess.WaitForExit();$selfProcess.Refresh()
$finalWorkerCpu=$workerProcess.TotalProcessorTime.TotalSeconds
$finalRedirectorCpu=if($workerProcess.Id -ne $jobProcess.Id){$jobProcess.TotalProcessorTime.TotalSeconds}else{0.}
$supervisorCpu=$selfProcess.TotalProcessorTime.TotalSeconds-$selfCpuStart
$total=$finalWorkerCpu+$finalRedirectorCpu+$supervisorCpu
$receipt=[ordered]@{started_utc=$started.ToString('o');finished_utc=[DateTimeOffset]::UtcNow.ToString('o');child_exit_code=$jobProcess.ExitCode;stop_reason=$stopReason;
    worker_pid=$workerProcess.Id;redirector_pid=$jobProcess.Id;worker_nonce_handshake_verified=$true;mask=$chosenCpuMask;
    worker_cpu_seconds=$finalWorkerCpu;redirector_cpu_seconds=$finalRedirectorCpu;supervisor_cpu_seconds=$supervisorCpu;total_new_cpu_seconds=$total;
    observed_peak_working_set_bytes=$peakRss;watchdog_poll_ms=250;cpu_limit_seconds=3000;watchdog_cpu_threshold_seconds=2990;
    worker_sha256=(Get-FileHash -LiteralPath $scriptPath -Algorithm SHA256).Hash.ToLowerInvariant();launcher_sha256=(Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()}
$receipt | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding ascii
$public=[ordered]@{status='PROCESS_FINISHED';child_exit_code=$jobProcess.ExitCode;stop_reason=$stopReason;worker_nonce_handshake_verified=$true;mask=$chosenCpuMask;
    worker_cpu_seconds=$finalWorkerCpu;redirector_cpu_seconds=$finalRedirectorCpu;supervisor_cpu_seconds=$supervisorCpu;total_new_cpu_seconds=$total;
    observed_peak_working_set_bytes=$peakRss;cpu_limit_seconds=3000;watchdog_cpu_threshold_seconds=2990;
    historical_measured_cpu_seconds=591.375;resume01_cpu_upper_bound_seconds=589;resume01_extra_reserve_seconds=5;
    original_continuation_budget_conservative_used_seconds=(589+5+$total);
    private_receipt_sha256=(Get-FileHash -LiteralPath $receiptPath -Algorithm SHA256).Hash.ToLowerInvariant()}
$public | ConvertTo-Json | Set-Content -LiteralPath $summaryPath -Encoding ascii
$public | ConvertTo-Json -Compress
if($stopReason){exit 2}
exit $jobProcess.ExitCode
