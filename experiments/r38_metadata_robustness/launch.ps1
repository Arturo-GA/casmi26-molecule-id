$ErrorActionPreference='Stop'
$r38Root='C:\Kaggle\CASMI 2026'
$r38Dir=Join-Path $r38Root 'experiments\r38_metadata_robustness'
$r38State=Get-Content -LiteralPath (Join-Path $r38Dir 'state.json') -Raw | ConvertFrom-Json
if ($r38State.stage -ne 'READY_TO_RUN') { throw 'R38 is not ready' }
$r38ReceiptPath=Join-Path $r38Dir 'launch_receipt.json'
if (Test-Path -LiteralPath $r38ReceiptPath) { throw 'Existing receipt; do not duplicate' }
$r38Receipt=[ordered]@{experiment='R38';status='LAUNCH_REQUESTED';utc=[DateTime]::UtcNow.ToString('o');local_gpu=$true;cpu_threads=1;new_training=$false;hidden=$true;automatic_retry=$false}
$r38Receipt | ConvertTo-Json | Set-Content -LiteralPath $r38ReceiptPath -Encoding utf8
$r38Proc=Start-Process -FilePath (Join-Path $r38Root '.venv\Scripts\python.exe') -ArgumentList @('-I','-B',('"'+(Join-Path $r38Dir 'run.py')+'"')) -WorkingDirectory $r38Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $r38Dir 'run.log') -RedirectStandardError (Join-Path $r38Dir 'error.log') -PassThru
$r38Receipt.status='STARTED';$r38Receipt.pid=$r38Proc.Id
$r38Receipt | ConvertTo-Json | Set-Content -LiteralPath $r38ReceiptPath -Encoding utf8
$r38Receipt | ConvertTo-Json
