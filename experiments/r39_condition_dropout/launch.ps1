$ErrorActionPreference='Stop'
$r39Root='C:\Kaggle\CASMI 2026'
$r39Dir=Join-Path $r39Root 'experiments\r39_condition_dropout'
$r39State=Get-Content -LiteralPath (Join-Path $r39Dir 'state.json') -Raw | ConvertFrom-Json
if ($r39State.stage -ne 'READY_TO_RUN') { throw 'R39 not ready' }
$r39ReceiptPath=Join-Path $r39Dir 'launch_receipt.json'
if (Test-Path -LiteralPath $r39ReceiptPath) { throw 'Existing receipt, do not duplicate' }
$r39Receipt=[ordered]@{experiment='R39';status='LAUNCH_REQUESTED';utc=[DateTime]::UtcNow.ToString('o');gpu='local RTX5070Ti';cpu_threads=1;hidden=$true;automatic_retry=$false}
$r39Receipt | ConvertTo-Json | Set-Content -LiteralPath $r39ReceiptPath -Encoding utf8
$r39Proc=Start-Process -FilePath (Join-Path $r39Root '.venv\Scripts\python.exe') -ArgumentList @('-I','-B',('"'+(Join-Path $r39Dir 'run.py')+'"')) -WorkingDirectory $r39Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $r39Dir 'run.log') -RedirectStandardError (Join-Path $r39Dir 'error.log') -PassThru
$r39Receipt.status='STARTED';$r39Receipt.pid=$r39Proc.Id
$r39Receipt | ConvertTo-Json | Set-Content -LiteralPath $r39ReceiptPath -Encoding utf8
$r39Receipt | ConvertTo-Json
