$ErrorActionPreference='Stop'
$root='C:\Kaggle\CASMI 2026'
$exp=Join-Path $root 'experiments\r47_multiview_outer'
$receipt=Join-Path $exp 'launch_receipt.json'
if (Test-Path -LiteralPath $receipt) { throw 'Existing R47 receipt: reconcile before any launch.' }
$exe=Join-Path $root '.venv\Scripts\python.exe'
$script=Join-Path $exp 'run.py'
$process=Start-Process -FilePath $exe -ArgumentList @('-I','-B',('"'+$script+'"')) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $exp 'run.log') -RedirectStandardError (Join-Path $exp 'error.log')
$record=@{experiment='R47';utc=[DateTime]::UtcNow.ToString('o');pid=$process.Id;phase='frozen outer4096 multiview evaluation and controls';cpu_threads=1;gpu_cap_gib=6;automatic_retry=$false}
$record | ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
$record | ConvertTo-Json
