$ErrorActionPreference = 'Stop'
$taskRoot = 'C:\Kaggle\CASMI 2026'
$experimentPath = Join-Path $taskRoot 'experiments\r51_destination_selector'
$receiptPath = Join-Path $experimentPath 'learning_receipt.json'
if (Test-Path -LiteralPath $receiptPath) { throw 'Learning coordinator receipt exists; reconcile, never duplicate.' }
$worker = Start-Process -FilePath (Join-Path $taskRoot '.venv\Scripts\python.exe') -ArgumentList @('-I','-B','experiments/r51_destination_selector/run_learning.py') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $experimentPath 'coordinator.log') -RedirectStandardError (Join-Path $experimentPath 'coordinator_error.log') -PassThru
@{experiment='R51';pid=$worker.Id;utc=[DateTime]::UtcNow.ToString('o');phase='WAIT_PREPARATION_THEN_CHAIN';automatic_retry=$false;cpu_threads=1;local_gpu_cap_gib=6} | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
Get-Content -LiteralPath $receiptPath
