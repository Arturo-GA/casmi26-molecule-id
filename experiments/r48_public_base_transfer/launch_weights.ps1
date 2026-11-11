$ErrorActionPreference='Stop'
$root='C:\Kaggle\CASMI 2026'
$exp=Join-Path $root 'experiments\r48_public_base_transfer'
$receipt=Join-Path $exp 'weights_launch_receipt.json'
if(Test-Path -LiteralPath $receipt){throw 'Existing R48 weights receipt; reconcile first.'}
$exe='C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe'
$script=Join-Path $exp 'external_weights.py'
$process=Start-Process -FilePath $exe -ArgumentList @('-I','-B',('"'+$script+'"')) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $exp 'weights.log') -RedirectStandardError (Join-Path $exp 'weights_error.log')
$record=@{experiment='R48';utc=[DateTime]::UtcNow.ToString('o');pid=$process.Id;phase='external query-only frozen weight extraction';cpu_threads=1;gpu_cap_gib=6;automatic_retry=$false}
$record | ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
$record | ConvertTo-Json
