$ErrorActionPreference = 'Stop'
$root = 'C:\Kaggle\CASMI 2026'
$experiment = Join-Path $root 'experiments\r46_learned_multiview'
$receipt = Join-Path $experiment 'training_launch_receipt.json'
if (Test-Path -LiteralPath $receipt) { throw 'Existing training receipt: reconcile before any launch.' }
if (-not (Test-Path -LiteralPath (Join-Path $experiment 'TRAINING_FREEZE.json'))) { throw 'Missing training freeze.' }
$exe = Join-Path $root '.venv\Scripts\python.exe'
$script = Join-Path $experiment 'run_training.py'
$process = Start-Process -FilePath $exe -ArgumentList @('-I','-B',('"' + $script + '"')) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $experiment 'training.log') -RedirectStandardError (Join-Path $experiment 'training_error.log')
$record = @{experiment='R46';phase='3 selectors x3 seeds,8epochs; locked B evaluation and audit chained';utc=[DateTime]::UtcNow.ToString('o');pid=$process.Id;cpu_threads=1;gpu_cap_gib=6;automatic_retry=$false}
$record | ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
$record | ConvertTo-Json
