$ErrorActionPreference='Stop'
$root='C:\Kaggle\CASMI 2026'
$exp=Join-Path $root 'experiments\r48_public_base_transfer'
$receipt=Join-Path $exp 'public_continuation_receipt.json'
if(Test-Path -LiteralPath $receipt){throw 'Existing continuation receipt; reconcile first.'}
if(-not(Test-Path -LiteralPath (Join-Path $exp 'BRIDGE_REPAIR.json'))){throw 'Missing repair record.'}
$exe=Join-Path $root '.venv\Scripts\python.exe'
$script=Join-Path $exp 'continue_public_after_bridge.py'
$process=Start-Process -FilePath $exe -ArgumentList @('-I','-B',('"'+$script+'"')) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $exp 'public_continuation.log') -RedirectStandardError (Join-Path $exp 'public_continuation_error.log')
$record=@{experiment='R48';utc=[DateTime]::UtcNow.ToString('o');pid=$process.Id;phase='continue public inference after parquet-to-npz reference bridge';preparation_repeated=$false;automatic_retry=$false}
$record | ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
$record | ConvertTo-Json
