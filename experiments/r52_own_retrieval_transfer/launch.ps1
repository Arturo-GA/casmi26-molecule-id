$ErrorActionPreference = 'Stop'
$taskRoot = 'C:\Kaggle\CASMI 2026'
$experimentPath = Join-Path $taskRoot 'experiments\r52_own_retrieval_transfer'
$receiptPath = Join-Path $experimentPath 'launch_receipt.json'
if (Test-Path -LiteralPath $receiptPath) { throw 'Receipt exists; reconcile first.' }
$worker = Start-Process -FilePath (Join-Path $taskRoot '.venv\Scripts\python.exe') -ArgumentList @('-I','-B','experiments/r52_own_retrieval_transfer/run.py') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $experimentPath 'run.log') -RedirectStandardError (Join-Path $experimentPath 'error.log') -PassThru
@{experiment='R52';pid=$worker.Id;utc=[DateTime]::UtcNow.ToString('o');automatic_retry=$false;cpu_threads=1;gpu=$false;estimate_minutes=@(15,30)} | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
Get-Content -LiteralPath $receiptPath
