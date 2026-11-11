$ErrorActionPreference='Stop'
$r42Root='C:\Kaggle\CASMI 2026'
$r42Dir=Join-Path $r42Root 'experiments\r42_isomer_discriminative_bits'
$r42State=Get-Content -LiteralPath (Join-Path $r42Dir 'state.json') -Raw | ConvertFrom-Json
if ($r42State.stage -ne 'READY_TO_RUN') { throw 'R42 not ready' }
$r42ReceiptPath=Join-Path $r42Dir 'launch_receipt.json'
if (Test-Path -LiteralPath $r42ReceiptPath) { throw 'Existing receipt; reconcile before any action' }
$r42Receipt=[ordered]@{experiment='R42';status='LAUNCH_REQUESTED';utc=[DateTime]::UtcNow.ToString('o');gpu='local RTX5070Ti';cpu_threads=1;hidden=$true;automatic_retry=$false}
$r42Receipt | ConvertTo-Json | Set-Content -LiteralPath $r42ReceiptPath -Encoding utf8
$r42Proc=Start-Process -FilePath (Join-Path $r42Root '.venv\Scripts\python.exe') -ArgumentList @('-I','-B',('"'+(Join-Path $r42Dir 'run.py')+'"')) -WorkingDirectory $r42Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $r42Dir 'run.log') -RedirectStandardError (Join-Path $r42Dir 'error.log') -PassThru
$r42Receipt.status='STARTED';$r42Receipt.pid=$r42Proc.Id
$r42Receipt | ConvertTo-Json | Set-Content -LiteralPath $r42ReceiptPath -Encoding utf8
$r42Receipt | ConvertTo-Json
