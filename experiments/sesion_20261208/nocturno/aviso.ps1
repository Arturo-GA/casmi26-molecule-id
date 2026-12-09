param([switch]$Validar, [string]$Texto = 'Los cálculos locales de CASMI terminaron. Revisa nocturno\CIERRE.md.')
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$sesion = [System.Diagnostics.Process]::GetCurrentProcess().SessionId
$explorador = Get-Process -Name explorer -ErrorAction SilentlyContinue | Where-Object SessionId -eq $sesion
if (-not [Environment]::UserInteractive -or -not $explorador) {
    throw "Escritorio de Windows no disponible para la sesion $sesion"
}
$icono = New-Object System.Windows.Forms.NotifyIcon
try {
    $icono.Icon = [System.Drawing.SystemIcons]::Information
    $icono.Text = 'CASMI'
    if ($Validar) {
        Write-Output "Aviso local listo en el escritorio de Windows, sesion $sesion"
        return
    }
    $icono.Visible = $true
    $icono.ShowBalloonTip(10000, 'CASMI - Lote local terminado', $Texto, [System.Windows.Forms.ToolTipIcon]::Info)
    for ($i = 0; $i -lt 40; $i++) {
        [System.Windows.Forms.Application]::DoEvents()
        Start-Sleep -Milliseconds 250
    }
} finally {
    $icono.Dispose()
}

