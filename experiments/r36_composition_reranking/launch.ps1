$ErrorActionPreference='Stop'
$r36Root='C:\Kaggle\CASMI 2026'
$r36Dir=Join-Path $r36Root 'experiments\r36_composition_reranking'
$r36Receipt=Join-Path $r36Dir 'launch_receipt.json'
if(Test-Path -LiteralPath $r36Receipt){throw 'Existing R36 receipt: reconcile before repeating.'}
$r36State=Get-Content -LiteralPath (Join-Path $r36Dir 'state.json') -Raw | ConvertFrom-Json
if($r36State.stage -ne 'READY_TO_START'){throw 'R36 preflight/freeze not ready.'}
$r36Python=Join-Path $r36Root '.venv\Scripts\python.exe'
$r36Info=[ordered]@{experiment='R36';cpu_threads=1;new_network_training=$false;local_gpu=$false;automatic_retry=$false;hidden=$true;launched_utc=[DateTime]::UtcNow.ToString('o');status='LAUNCHING';estimated_compute_minutes=@(10,25)}
$r36Info | ConvertTo-Json | Set-Content -LiteralPath $r36Receipt -Encoding utf8
try{
    $r36Process=Start-Process -FilePath $r36Python -ArgumentList @('-I','-B','experiments\r36_composition_reranking\run.py') -WorkingDirectory $r36Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $r36Dir 'run.log') -RedirectStandardError (Join-Path $r36Dir 'error.log') -PassThru
    $r36Info.pid=$r36Process.Id;$r36Info.status='PROCESS_CREATED_PENDING_PROGRESS_VERIFICATION'
    $r36Info | ConvertTo-Json | Set-Content -LiteralPath $r36Receipt -Encoding utf8
    $r36Info | ConvertTo-Json
}catch{
    $r36Info.status='LAUNCH_ERROR';$r36Info.error=$_.Exception.Message
    $r36Info | ConvertTo-Json | Set-Content -LiteralPath $r36Receipt -Encoding utf8
    throw
}
