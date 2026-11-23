# Run a command on, or copy files to and from, the pod of one CASMI experiment (direct SSH, so scp works).
#
#   powershell -ExecutionPolicy Bypass -File tools\runpod\transport.ps1 run  -Name casmi-smoke -Remote "nvidia-smi"
#   powershell -ExecutionPolicy Bypass -File tools\runpod\transport.ps1 push -Name casmi-smoke -Local C:\path\file -Remote /workspace/file
#   powershell -ExecutionPolicy Bypass -File tools\runpod\transport.ps1 pull -Name casmi-smoke -Remote /workspace/out.json -Local C:\path\out.json
param(
    [Parameter(Mandatory = $true, Position = 0)][ValidateSet('run', 'push', 'pull')][string]$Action,
    [Parameter(Mandatory = $true)][ValidatePattern('^casmi-[a-z0-9-]{3,40}$')][string]$Name,
    [Parameter(Mandatory = $true)][string]$Remote,
    [string]$Local
)
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$state = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot "runs\$Name\pod.json") | ConvertFrom-Json
$secure = Get-Content -LiteralPath (Join-Path $env:LOCALAPPDATA 'Runpod\kaggle-gpu.key') | ConvertTo-SecureString
$headers = @{ Authorization = 'Bearer ' + ([pscredential]::new('Runpod', $secure)).GetNetworkCredential().Password.Trim() }
$pod = Invoke-RestMethod -Uri "https://api.runpod.io/v2/pods/$($state.id)" -Headers $headers -MaximumRedirection 0 -TimeoutSec 20
if ($pod.name -ne $Name) { throw 'The pod of the receipt has another name.' }
$endpoint = $pod.ssh.direct
if (-not $endpoint.host -or -not $endpoint.port) { throw 'Direct SSH is not ready yet.' }
$sshDir = Join-Path $env:LOCALAPPDATA 'Runpod\casmi-ssh'
$dest = $endpoint.username + '@' + $endpoint.host
$opts = @('-i', (Join-Path $sshDir $Name), '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new',
    '-o', ('UserKnownHostsFile=' + (Join-Path $sshDir "$Name.knownhosts")), '-o', 'ServerAliveInterval=15', '-o', 'ConnectTimeout=12')
if ($Action -eq 'run') {
    & "$env:WINDIR\System32\OpenSSH\ssh.exe" @opts -p $endpoint.port $dest $Remote
} elseif ($Action -eq 'push') {
    if (-not $Local) { throw 'push needs -Local.' }
    & "$env:WINDIR\System32\OpenSSH\scp.exe" @opts -P $endpoint.port $Local ("${dest}:" + $Remote)
} else {
    if (-not $Local) { throw 'pull needs -Local.' }
    & "$env:WINDIR\System32\OpenSSH\scp.exe" @opts -P $endpoint.port ("${dest}:" + $Remote) $Local
}
exit $LASTEXITCODE
