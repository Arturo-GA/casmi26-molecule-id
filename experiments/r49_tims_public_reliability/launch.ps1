$ErrorActionPreference = 'Stop'
$taskRoot = 'C:\Kaggle\CASMI 2026'
$experimentPath = Join-Path $taskRoot 'experiments\r49_tims_public_reliability'
$receiptPath = Join-Path $experimentPath 'launch_receipt.json'
if (Test-Path -LiteralPath $receiptPath) { throw 'A launch receipt already exists; reconcile before any action.' }
$worker = Start-Process -FilePath (Join-Path $taskRoot '.venv\Scripts\python.exe') -ArgumentList @('-I','-B','experiments/r49_tims_public_reliability/run.py') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $experimentPath 'coordinator.log') -RedirectStandardError (Join-Path $experimentPath 'coordinator_error.log') -PassThru
@{experiment='R49';pid=$worker.Id;utc=[DateTime]::UtcNow.ToString('o');automatic_retry=$false;local_gpu_cap_gib=6;cpu_threads=1;estimated_minutes=@(30,60)} | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
Get-Content -LiteralPath $receiptPath
