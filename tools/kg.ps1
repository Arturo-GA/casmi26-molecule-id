<#
Atajos de Kaggle para este proyecto (usa la CLI de .venv y las credenciales de ~/.kaggle).

  tools\kg.ps1 check                              # acceso de solo lectura: archivos, envios y cupo
  tools\kg.ps1 submissions                        # envios a la competencia y sus puntajes
  tools\kg.ps1 limits                             # cupo de envios restante
  tools\kg.ps1 kernel-status <usuario/slug>
  tools\kg.ps1 kernel-output <usuario/slug> <carpeta-destino>
  tools\kg.ps1 kernel-pull   <usuario/slug> <carpeta-destino>     # codigo + metadata
  tools\kg.ps1 kernel-push   <carpeta> [-Gpu] [-TimeoutSec 28800] [-AllowPublic]
  tools\kg.ps1 dataset-create  <carpeta>
  tools\kg.ps1 dataset-version <carpeta> -Message "..."
  tools\kg.ps1 submit <usuario/slug> -Version N -Message "..." -Yes

Tres acciones distintas:
  kernel-push  sube una version del notebook/script Y la ejecuta en Kaggle (consume cuota de GPU si -Gpu).
               No envia nada a la competencia. Es privado salvo que la metadata diga lo contrario.
  submit       envia a la competencia la salida submission.csv de una version YA ejecutada.
               Consume cupo diario (5/dia). Exige -Yes.
  Publicar     (hacer publico un notebook/dataset) solo ocurre si is_private=false; kernel-push lo
               rechaza sin -AllowPublic.
#>
param(
    [Parameter(Mandatory, Position = 0)]
    [ValidateSet('check', 'submissions', 'limits', 'kernel-status', 'kernel-output', 'kernel-pull',
        'kernel-push', 'dataset-create', 'dataset-version', 'submit')]
    [string]$Command,
    [Parameter(Position = 1)][string]$Target,
    [Parameter(Position = 2)][string]$Dest,
    [string]$Message,
    [int]$Version = 0,
    [int]$TimeoutSec = 28800,
    [switch]$Gpu,
    [switch]$AllowPublic,
    [switch]$Yes
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Kaggle = Join-Path $Root '.venv\Scripts\kaggle.exe'
$Comp = 'enveda-CASMI26-molecule-id-mass-spectra'
if (-not (Test-Path $Kaggle)) { throw "Falta $Kaggle. Crear el entorno: ver CLAUDE.md" }
$env:PYTHONUTF8 = '1'

function Need($value, $what) { if (-not $value) { throw "Falta $what" } }

switch ($Command) {
    'check' {
        & $Kaggle competitions files -c $Comp
        & $Kaggle competitions submissions -c $Comp | Select-Object -First 8
        & $Kaggle competitions submission-limits $Comp
    }
    'submissions' { & $Kaggle competitions submissions -c $Comp }
    'limits' { & $Kaggle competitions submission-limits $Comp }
    'kernel-status' { Need $Target 'usuario/slug'; & $Kaggle kernels status $Target }
    'kernel-output' {
        Need $Target 'usuario/slug'; Need $Dest 'carpeta destino'
        & $Kaggle kernels output $Target -p $Dest --page-size 200
    }
    'kernel-pull' {
        Need $Target 'usuario/slug'; Need $Dest 'carpeta destino'
        & $Kaggle kernels pull $Target -p $Dest -m
    }
    'kernel-push' {
        Need $Target 'carpeta con kernel-metadata.json'
        $meta = Get-Content (Join-Path $Target 'kernel-metadata.json') -Raw | ConvertFrom-Json
        if (-not $meta.is_private -and -not $AllowPublic) { throw "$($meta.id) tiene is_private=false; usar -AllowPublic para publicarlo." }
        if ($meta.enable_internet) { Write-Warning 'enable_internet=true: la competencia exige notebooks sin internet para enviar.' }
        $pushArgs = @('kernels', 'push', '-p', $Target, '-t', $TimeoutSec)
        if ($Gpu) { $pushArgs += @('--accelerator', 'NvidiaTeslaT4') }
        & $Kaggle @pushArgs
    }
    'dataset-create' { Need $Target 'carpeta con dataset-metadata.json'; & $Kaggle datasets create -p $Target }
    'dataset-version' {
        Need $Target 'carpeta con dataset-metadata.json'; Need $Message '-Message'
        & $Kaggle datasets version -p $Target -m $Message
    }
    'submit' {
        Need $Target 'usuario/slug'; Need $Message '-Message'
        if ($Version -lt 1) { throw 'Falta -Version (version del notebook ya ejecutada).' }
        if (-not $Yes) { throw 'submit consume cupo de la competencia: repetir con -Yes.' }
        & $Kaggle competitions submission-limits $Comp
        & $Kaggle competitions submit $Comp -k $Target -v $Version -f submission.csv -m $Message
    }
}
exit $LASTEXITCODE
