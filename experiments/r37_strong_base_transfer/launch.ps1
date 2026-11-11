$ErrorActionPreference = 'Stop'
$r37Root = 'C:\Kaggle\CASMI 2026'
$r37Dir = Join-Path $r37Root 'experiments\r37_strong_base_transfer'
$r37State = Get-Content -LiteralPath (Join-Path $r37Dir 'state.json') -Raw | ConvertFrom-Json
if ($r37State.stage -ne 'READY_TO_RUN') { throw 'R37 not ready; do not duplicate' }
$r37ReceiptPath = Join-Path $r37Dir 'launch_receipt.json'
if (Test-Path -LiteralPath $r37ReceiptPath) { throw 'Launch receipt exists; reconcile instead of relaunching' }
$r37Receipt = [ordered]@{ experiment='R37'; status='LAUNCH_REQUESTED'; utc=[DateTime]::UtcNow.ToString('o'); local_gpu=$true; cpu_threads=1; new_training=$false; automatic_retry=$false; hidden=$true }
$r37Receipt | ConvertTo-Json | Set-Content -LiteralPath $r37ReceiptPath -Encoding utf8
$r37Proc = Start-Process -FilePath (Join-Path $r37Root '.venv\Scripts\python.exe') -ArgumentList @('-I','-B',('"'+(Join-Path $r37Dir 'run.py')+'"')) -WorkingDirectory $r37Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $r37Dir 'run.log') -RedirectStandardError (Join-Path $r37Dir 'error.log') -PassThru
$r37Receipt.status='STARTED'
$r37Receipt.pid=$r37Proc.Id
$r37Receipt | ConvertTo-Json | Set-Content -LiteralPath $r37ReceiptPath -Encoding utf8
$r37Receipt | ConvertTo-Json
