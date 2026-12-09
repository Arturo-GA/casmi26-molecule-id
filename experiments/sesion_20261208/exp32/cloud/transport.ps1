param(
    [Parameter(Mandatory)][ValidateSet('Probe', 'Run', 'Send', 'Get')][string]$Action,
    [string]$Command,
    [string]$LocalPath,
    [string]$RemoteName,
    [string]$Ctl = 'C:/Users/MSI/Documents/Codex/Herramientas/runpodctl.exe'
)

$ErrorActionPreference = 'Stop'
$lease = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'lease.json') | ConvertFrom-Json
$keyFolder = Join-Path ([IO.Path]::GetTempPath()) $lease.name
$keyFile = Join-Path $keyFolder 'transport'
$knownHosts = Join-Path $keyFolder 'known_hosts'
$metadata = & $Ctl pod get $lease.id 2>&1 | Out-String | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $metadata.id -ne $lease.id) { throw 'The FLARE Pod is no longer active' }
if ($metadata.name -ne $lease.name -or ! (Test-Path -LiteralPath $keyFile)) { throw 'The FLARE lease does not match its SSH key' }
$port = $metadata.ssh.port
$ipAddress = $metadata.ssh.ip
if (!$port -or !$ipAddress) {
    $mapping = $metadata.runtime.ports | Where-Object privatePort -eq 22 | Select-Object -First 1
    $port = $mapping.publicPort
    $ipAddress = $mapping.ip
}
if (!$port -or !$ipAddress) { throw "RunPod has not assigned the FLARE SSH port yet ($($metadata.runtimeStatus))" }
$options = @('-i', $keyFile, '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes',
             '-o', 'ConnectTimeout=7', '-o', 'StrictHostKeyChecking=accept-new',
             '-o', "UserKnownHostsFile=$knownHosts")
$endpoint = "root@$ipAddress"

if ($Action -eq 'Probe') {
    & ssh @options -p $port $endpoint 'test -f /workspace/flare/ready && echo ready || (echo installing; tail -n 6 /var/log/flare-python.log)'
} elseif ($Action -eq 'Run') {
    if (!$Command) { throw 'Specify the remote command' }
    & ssh @options -p $port $endpoint $Command
} else {
    if (!$LocalPath -or $RemoteName -notmatch '^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$') { throw 'Specify an exact local path and a remote filename' }
    $remoteFile = "${endpoint}:/workspace/flare/$RemoteName"
    if ($Action -eq 'Send') {
        & scp @options -P $port $LocalPath $remoteFile
    } else {
        & scp @options -P $port $remoteFile $LocalPath
    }
}
exit $LASTEXITCODE
