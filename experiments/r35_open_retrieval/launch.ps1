$ErrorActionPreference = 'Stop'
$r35Root = 'C:\Kaggle\CASMI 2026'
$r35Dir = Join-Path $r35Root 'experiments\r35_open_retrieval'
$r35Receipt = Join-Path $r35Dir 'launch_receipt.json'
if (Test-Path -LiteralPath $r35Receipt) { throw 'Existing R35 receipt: reconcile before a repeated launch.' }
$r35State = Get-Content -LiteralPath (Join-Path $r35Dir 'state.json') -Raw | ConvertFrom-Json
if ($r35State.stage -ne 'READY_TO_START') { throw 'R35 freeze and preflight are not ready.' }
$r35Python = Join-Path $r35Root '.venv\Scripts\python.exe'
$r35Info = [ordered]@{experiment='R35';new_training=$false;cpu_threads=1;local_gpu=$false;automatic_retry=$false;hidden=$true;interpreter=$r35Python;launched_utc=[DateTime]::UtcNow.ToString('o');estimated_hours=@(8,12);status='LAUNCHING'}
$r35Info | ConvertTo-Json | Set-Content -LiteralPath $r35Receipt -Encoding utf8
try {
    $r35Process = Start-Process -FilePath $r35Python -ArgumentList @('-I','-B','experiments\r35_open_retrieval\run.py') -WorkingDirectory $r35Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $r35Dir 'run.log') -RedirectStandardError (Join-Path $r35Dir 'error.log') -PassThru
    $r35Info.pid = $r35Process.Id
    $r35Info.status = 'PROCESS_CREATED_PENDING_PROGRESS_VERIFICATION'
    $r35Info | ConvertTo-Json | Set-Content -LiteralPath $r35Receipt -Encoding utf8
    $r35Info | ConvertTo-Json
} catch {
    $r35Info.status = 'LAUNCH_ERROR';$r35Info.error = $_.Exception.Message
    $r35Info | ConvertTo-Json | Set-Content -LiteralPath $r35Receipt -Encoding utf8
    throw
}
