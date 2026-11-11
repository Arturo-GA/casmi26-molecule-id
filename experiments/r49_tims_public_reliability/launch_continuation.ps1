$ErrorActionPreference = 'Stop'
$taskRoot = 'C:\Kaggle\CASMI 2026'
$experimentPath = Join-Path $taskRoot 'experiments\r49_tims_public_reliability'
$receiptPath = Join-Path $experimentPath 'continuation_receipt.json'
if (Test-Path -LiteralPath $receiptPath) { throw 'Continuation receipt exists; reconcile, do not repeat.' }
$worker = Start-Process -FilePath (Join-Path $taskRoot '.venv\Scripts\python.exe') -ArgumentList @('-I','-B','experiments/r49_tims_public_reliability/continue_run.py') -WorkingDirectory $taskRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $experimentPath 'continuation.log') -RedirectStandardError (Join-Path $experimentPath 'continuation_error.log') -PassThru
@{experiment='R49';pid=$worker.Id;utc=[DateTime]::UtcNow.ToString('o');automatic_retry=$false;resume_committed_fingerprints=1500;query_extraction_repeated=$false} | ConvertTo-Json | Set-Content -LiteralPath $receiptPath -Encoding utf8
Get-Content -LiteralPath $receiptPath
