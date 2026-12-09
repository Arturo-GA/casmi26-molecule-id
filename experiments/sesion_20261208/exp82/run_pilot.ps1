param(
    [double]$Minutes = 150,
    [ValidateSet(1, 2, 3, 4)][int]$Threads = 2,
    [int]$BatchSize = 6,
    [switch]$SealPartial
)

$ErrorActionPreference = 'Stop'
$CasmiResearchPython = 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/.venv/Scripts/python.exe'
& $CasmiResearchPython (Join-Path $PSScriptRoot 'run_cpu.py') --minutes $Minutes --threads $Threads --batch-size $BatchSize
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$Exp82EvalArgs = @()
if ($SealPartial) { $Exp82EvalArgs += '--partial' }
& $CasmiResearchPython (Join-Path $PSScriptRoot 'evaluate_frozen.py') @Exp82EvalArgs
exit $LASTEXITCODE
