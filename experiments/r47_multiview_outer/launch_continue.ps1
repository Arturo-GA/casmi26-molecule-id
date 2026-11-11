$ErrorActionPreference='Stop'
$root='C:\Kaggle\CASMI 2026'
$exp=Join-Path $root 'experiments\r47_multiview_outer'
$receipt=Join-Path $exp 'continuation_receipt.json'
if(Test-Path -LiteralPath $receipt){throw 'Existing continuation receipt; reconcile first.'}
if(-not(Test-Path -LiteralPath (Join-Path $exp 'LOGGING_FIX.json'))){throw 'Missing repair record.'}
$exe=Join-Path $root '.venv\Scripts\python.exe'
$script=Join-Path $exp 'continue_after_logging_fix.py'
$process=Start-Process -FilePath $exe -ArgumentList @('-I','-B',('"'+$script+'"')) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $exp 'continuation.log') -RedirectStandardError (Join-Path $exp 'continuation_error.log')
$record=@{experiment='R47';utc=[DateTime]::UtcNow.ToString('o');pid=$process.Id;phase='continue at inference after preparation logging fix';preparation_repeated=$false;automatic_retry=$false}
$record | ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
$record | ConvertTo-Json
