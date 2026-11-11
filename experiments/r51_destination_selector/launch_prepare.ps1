$ErrorActionPreference = 'Stop'
$taskRoot = 'C:\Kaggle\CASMI 2026'
$experimentPath = Join-Path $taskRoot 'experiments\r51_destination_selector'
$receiptPath = Join-Path $experimentPath 'prepare_receipt.json'
if (Test-Path -LiteralPath $receiptPath) { throw 'Preparation receipt exists; do not repeat.' }
$worker = Start-Process -FilePath (Join-Path $taskRoot '.venv\Scripts\python.exe') -ArgumentList @('-I','-B','experiments/r51_destination_selector/prepare.py') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $experimentPath 'prepare.log') -RedirectStandardError (Join-Path $experimentPath 'prepare_error.log') -PassThru
@{experiment='R51';pid=$worker.Id;utc=[DateTime]::UtcNow.ToString('o');phase='CPU_PREPARATION';automatic_retry=$false;cpu_threads=1;estimated_total_hours=@(1,2)} | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
Get-Content -LiteralPath $receiptPath
