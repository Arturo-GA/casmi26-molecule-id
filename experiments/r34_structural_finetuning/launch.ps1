$ErrorActionPreference = 'Stop'
$r34Root = 'C:\Kaggle\CASMI 2026'
$r34Dir = Join-Path $r34Root 'experiments\r34_structural_finetuning'
$r34Receipt = Join-Path $r34Dir 'launch_receipt.json'
if (Test-Path -LiteralPath $r34Receipt) { throw 'Existing R34 launch receipt: reconcile before any repeat.' }
$r34State = Get-Content -LiteralPath (Join-Path $r34Dir 'state.json') -Raw | ConvertFrom-Json
if ($r34State.stage -ne 'READY_TO_START') { throw 'R34 preflight/freeze not ready.' }
$r34Python = 'C:\Users\Arturo\Documents\Codex\2026-10-04\https-github-com-arturo-ga-https\work\rsna-active\.venv\Scripts\python.exe'
$r34Info = [ordered]@{experiment='R34';local_gpu=$true;mode='fresh';automatic_retry=$false;hidden=$true;interpreter=$r34Python;launched_utc=[DateTime]::UtcNow.ToString('o');status='LAUNCHING'}
$r34Info | ConvertTo-Json | Set-Content -LiteralPath $r34Receipt -Encoding utf8
try {
    $r34Process = Start-Process -FilePath $r34Python -ArgumentList @('-I','-B','experiments\r34_structural_finetuning\train.py') -WorkingDirectory $r34Root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $r34Dir 'training.log') -RedirectStandardError (Join-Path $r34Dir 'training_error.log') -PassThru
    $r34Info.pid = $r34Process.Id
    $r34Info.status = 'PROCESS_CREATED_PENDING_STEP_VERIFICATION'
    $r34Info | ConvertTo-Json | Set-Content -LiteralPath $r34Receipt -Encoding utf8
    $r34Info | ConvertTo-Json
} catch {
    $r34Info.status = 'LAUNCH_ERROR'
    $r34Info.error = $_.Exception.Message
    $r34Info | ConvertTo-Json | Set-Content -LiteralPath $r34Receipt -Encoding utf8
    throw
}
