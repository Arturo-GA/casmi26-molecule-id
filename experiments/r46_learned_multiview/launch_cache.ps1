$ErrorActionPreference='Stop'
$r46Root='C:\Kaggle\CASMI 2026'
$r46Dir=Join-Path $r46Root 'experiments\r46_learned_multiview'
$r46ReceiptPath=Join-Path $r46Dir 'cache_launch_receipt.json'
if (Test-Path -LiteralPath $r46ReceiptPath) { throw 'R46 cache receipt exists; reconcile first' }
$r46Receipt=[ordered]@{experiment='R46';phase='frozen feature cache, no new selector training yet';utc=[DateTime]::UtcNow.ToString('o');cpu_threads=1;gpu_cap_gib=6;automatic_retry=$false}
$r46Receipt | ConvertTo-Json | Set-Content -LiteralPath $r46ReceiptPath -Encoding utf8
$r46Proc=Start-Process -FilePath (Join-Path $r46Root '.venv\Scripts\python.exe') -ArgumentList @('-I','-B',('"'+(Join-Path $r46Dir 'run_cache.py')+'"')) -WorkingDirectory $r46Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $r46Dir 'cache.log') -RedirectStandardError (Join-Path $r46Dir 'cache_error.log') -PassThru
$r46Receipt.pid=$r46Proc.Id
$r46Receipt | ConvertTo-Json | Set-Content -LiteralPath $r46ReceiptPath -Encoding utf8
$r46Receipt | ConvertTo-Json
