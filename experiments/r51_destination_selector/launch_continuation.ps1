$ErrorActionPreference = 'Stop'
$taskRoot = 'C:\Kaggle\CASMI 2026'
$experimentPath = Join-Path $taskRoot 'experiments\r51_destination_selector'
$receiptPath = Join-Path $experimentPath 'continuation_receipt.json'
if (Test-Path -LiteralPath $receiptPath) { throw 'Continuation receipt exists; do not duplicate.' }
$worker = Start-Process -FilePath (Join-Path $taskRoot '.venv\Scripts\python.exe') -ArgumentList @('-I','-B','experiments/r51_destination_selector/continue_learning.py') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $experimentPath 'continuation.log') -RedirectStandardError (Join-Path $experimentPath 'continuation_error.log') -PassThru
@{experiment='R51';pid=$worker.Id;utc=[DateTime]::UtcNow.ToString('o');automatic_retry=$false;prefix_steps_replayed=30;preparation_repeated=$false;public_score_cache_repeated=$false} | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
Get-Content -LiteralPath $receiptPath
