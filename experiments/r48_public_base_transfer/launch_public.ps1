$ErrorActionPreference='Stop'
$root='C:\Kaggle\CASMI 2026'
$exp=Join-Path $root 'experiments\r48_public_base_transfer'
$receipt=Join-Path $exp 'public_launch_receipt.json'
if(Test-Path -LiteralPath $receipt){throw 'Existing public component receipt; reconcile first.'}
$exe=Join-Path $root '.venv\Scripts\python.exe'
$script=Join-Path $exp 'run_public.py'
$process=Start-Process -FilePath $exe -ArgumentList @('-I','-B',('"'+$script+'"')) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $exp 'public.log') -RedirectStandardError (Join-Path $exp 'public_error.log')
$record=@{experiment='R48';utc=[DateTime]::UtcNow.ToString('o');pid=$process.Id;phase='paired public neural component transfer; CPUprepare GPUinfer CPUevaluate audit';cpu_threads=1;gpu_cap_gib=6;automatic_retry=$false}
$record | ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
$record | ConvertTo-Json
