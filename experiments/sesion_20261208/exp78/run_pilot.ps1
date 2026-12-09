param(
    [double]$Minutes = 15,
    [ValidateSet(1, 2, 3, 4)][int]$Threads = 2,
    [int]$BatchSize = 6
)

$ErrorActionPreference = 'Stop'
$CasmiResearchPython = 'C:/Users/MSI/Documents/Codex/Proyectos/casmi26-molecule-id/.venv/Scripts/python.exe'
& $CasmiResearchPython (Join-Path $PSScriptRoot 'run.py') --minutes $Minutes --threads $Threads --batch-size $BatchSize
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $CasmiResearchPython (Join-Path $PSScriptRoot 'evaluate.py')
exit $LASTEXITCODE
