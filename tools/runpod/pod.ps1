# RunPod pods for CASMI 2026. Adapted from the pattern Codex proved in another project (per-experiment SSH key,
# local receipt with a deadline, a guard process that terminates the pod, identity check before any delete).
# Works in Windows PowerShell 5.1. The API key stays in the DPAPI-protected file that only this Windows user can
# read; it is never printed, never written and never passed on a command line.
#
#   powershell -ExecutionPolicy Bypass -File tools\runpod\pod.ps1 list
#   powershell -ExecutionPolicy Bypass -File tools\runpod\pod.ps1 create -Name casmi-smoke -Gpu "NVIDIA RTX A5000" -Minutes 30 -MaxHourly 0.35
#        (prints the plan and the cost ceiling; add -Yes to rent)
#   powershell -ExecutionPolicy Bypass -File tools\runpod\pod.ps1 status    -Name casmi-smoke
#   powershell -ExecutionPolicy Bypass -File tools\runpod\pod.ps1 terminate -Name casmi-smoke
#
# Receipts: tools\runpod\runs\<Name>\pod.json (id, times, ceiling) and released.json once termination is verified.
# Nothing is created without -Yes. Only pods whose name matches the receipt are ever deleted.
param(
    [Parameter(Mandatory = $true, Position = 0)][ValidateSet('list', 'create', 'status', 'extend', 'terminate', 'guard')][string]$Action,
    [ValidatePattern('^casmi-[a-z0-9-]{3,40}$')][string]$Name,
    [string]$Gpu = 'NVIDIA GeForce RTX 4090',
    [ValidateSet('SECURE', 'COMMUNITY')][string]$Cloud = 'SECURE',
    [string]$Image = 'runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404',
    [ValidateRange(20, 500)][int]$DiskGb = 60,
    [ValidateRange(5, 720)][int]$Minutes = 60,
    [decimal]$MaxHourly = 0,
    [switch]$Yes
)
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$api = 'https://api.runpod.io/v2/pods'
$keyFile = Join-Path $env:LOCALAPPDATA 'Runpod\kaggle-gpu.key'
$secure = Get-Content -LiteralPath $keyFile | ConvertTo-SecureString
$headers = @{ Authorization = 'Bearer ' + ([pscredential]::new('Runpod', $secure)).GetNetworkCredential().Password.Trim() }

function Invoke-Api([string]$Method, [string]$Url, [string]$Body) {
    # returns the HTTP status and the text; Windows PowerShell 5.1 throws on anything that is not 2xx
    try {
        $a = @{ Uri = $Url; Headers = $headers; Method = $Method; MaximumRedirection = 0; TimeoutSec = 45; UseBasicParsing = $true }
        if ($Body) { $a.Body = $Body; $a.ContentType = 'application/json' }
        $r = Invoke-WebRequest @a
        return @{ Status = [int]$r.StatusCode; Text = [string]$r.Content }
    } catch [System.Net.WebException] {
        $resp = $_.Exception.Response
        if ($null -eq $resp) { throw }
        $text = ''
        try { $s = $resp.GetResponseStream(); try { $s.Position = 0 } catch { }; $sr = New-Object IO.StreamReader($s); $text = $sr.ReadToEnd(); $sr.Close() } catch { }
        if (-not $text) { $text = "$($_.ErrorDetails)" }          # 5.1 often consumes the stream: the message is kept here
        return @{ Status = [int]$resp.StatusCode; Text = $text }
    }
}

function Show-Pod($p) {
    $ssh = $p.ssh.direct
    '  id {0} | name {1} | status {2} | USD/h {3} | ssh {4}' -f $p.id, $p.name, $p.status, $p.cost, $(if ($ssh.host) { "$($ssh.username)@$($ssh.host):$($ssh.port)" } else { 'not ready' })
}

if ($Action -eq 'list') {
    $r = Invoke-Api 'GET' $api
    if ($r.Status -ne 200) { throw "list returned HTTP $($r.Status)" }
    $pods = @(($r.Text | ConvertFrom-Json).pods)
    "pods in the account: $($pods.Count)"
    foreach ($p in $pods) { if ($p.id) { Show-Pod $p } }
    return
}

if (-not $Name) { throw 'This action needs -Name casmi-<experiment>.' }
$run = Join-Path $PSScriptRoot "runs\$Name"
$receipt = Join-Path $run 'pod.json'
$released = Join-Path $run 'released.json'
$sshDir = Join-Path $env:LOCALAPPDATA 'Runpod\casmi-ssh'
$sshKey = Join-Path $sshDir $Name

function Close-Pod($state) {
    $r = Invoke-Api 'GET' "$api/$($state.id)"
    if ($r.Status -eq 404) { return }
    if ($r.Status -ne 200) { throw 'Could not confirm the identity of the experiment pod.' }
    $d = $r.Text | ConvertFrom-Json
    if ($d.name -ne $Name) { throw 'The pod of the receipt has another name: not touching it.' }
    if ($d.status -eq 'TERMINATED') { return }
    $x = Invoke-Api 'DELETE' "$api/$($state.id)"
    if ($x.Status -notin 200, 202, 204, 404) { throw "Termination returned HTTP $($x.Status)" }
}

function Test-Closed($state) {
    $v = Invoke-Api 'GET' "$api/$($state.id)"
    return ($v.Status -eq 404 -or ($v.Status -eq 200 -and ($v.Text | ConvertFrom-Json).status -eq 'TERMINATED'))
}

if ($Action -eq 'create') {
    if ($MaxHourly -le 0) { throw 'Give -MaxHourly: the pod is closed at once if RunPod charges more per hour.' }
    $ceiling = [math]::Round($MaxHourly * $Minutes / 60, 2)
    "plan: $Name | $Gpu x1 | $Cloud | disk $DiskGb GB | image $Image"
    "deadline: $Minutes min | ceiling: $MaxHourly USD/h -> at most $ceiling USD of compute"
    if (-not $Yes) { 'rehearsal: nothing was created (add -Yes to rent).'; return }
    if (Test-Path -LiteralPath $receipt) { throw 'A receipt already exists for this name. Reconcile it before renting again.' }
    $r = Invoke-Api 'GET' $api
    if ($r.Status -ne 200) { throw "list returned HTTP $($r.Status)" }
    if (@(($r.Text | ConvertFrom-Json).pods | Where-Object { $_.name -eq $Name }).Count) { throw 'A pod with this name already exists.' }
    New-Item -ItemType Directory -Force -Path $run, $sshDir | Out-Null
    if (-not (Test-Path -LiteralPath $sshKey)) {
        & "$env:WINDIR\System32\OpenSSH\ssh-keygen.exe" -q -t ed25519 -N '""' -C $Name -f $sshKey
        if ($LASTEXITCODE -ne 0) { throw 'SSH key generation failed.' }
    }
    $body = @{
        name = $Name; image = $Image; cloud = $Cloud
        gpu = @{ id = $Gpu; count = 1 }
        disk = $DiskGb; ports = @('22/tcp'); startSsh = $true; startJupyter = $false
        env = @{ PUBLIC_KEY = (Get-Content -Raw -LiteralPath "$sshKey.pub").Trim() }
    } | ConvertTo-Json -Depth 5
    $start = [DateTimeOffset]::UtcNow
    $c = Invoke-Api 'POST' $api $body
    if ($c.Status -notin 200, 201, 202) { throw "RunPod HTTP $($c.Status): $($c.Text.Substring(0, [Math]::Min(300, $c.Text.Length)))" }
    $pod = $c.Text | ConvertFrom-Json
    if (-not $pod.id) { throw 'RunPod returned no pod id. Check `list` before retrying.' }
    $state = [ordered]@{ id = $pod.id; name = $Name; gpu = $Gpu; cloud = $Cloud; started_utc = $start.ToString('o')
        terminate_by = $start.AddMinutes($Minutes).ToString('o'); max_hourly = [string]$MaxHourly; cost = [string]$pod.cost }
    $state | ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
    try {
        $guard = Start-Process -FilePath "$env:WINDIR\System32\WindowsPowerShell\v1.0\powershell.exe" -WindowStyle Hidden -PassThru -ArgumentList @(
            '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"' + $PSCommandPath + '"'), 'guard', '-Name', $Name)
        "guard process: $($guard.Id) (terminates the pod at $($state.terminate_by))"
        if ([decimal]$pod.cost -gt $MaxHourly) { throw "Unexpected cost $($pod.cost) USD/h, above the ceiling." }
        Show-Pod $pod
    } catch { Close-Pod $state; throw }
    return
}

if (-not (Test-Path -LiteralPath $receipt)) { throw "No receipt for $Name." }
$state = Get-Content -Raw -LiteralPath $receipt | ConvertFrom-Json
if ($state.name -ne $Name -or $state.id -notmatch '^[a-zA-Z0-9-]+$') { throw 'Invalid receipt.' }

if ($Action -eq 'status') {
    $r = Invoke-Api 'GET' "$api/$($state.id)"
    if ($r.Status -ne 200) { "HTTP $($r.Status)"; return }
    Show-Pod ($r.Text | ConvertFrom-Json)
    "deadline: $($state.terminate_by)"
    return
}

if ($Action -eq 'extend') {
    # new deadline = now + Minutes; the old guard of this pod is stopped and a new one started
    $r = Invoke-Api 'GET' "$api/$($state.id)"
    if ($r.Status -ne 200) { throw "The pod is not reachable (HTTP $($r.Status)): not extending." }
    $d = $r.Text | ConvertFrom-Json
    if ($d.name -ne $Name -or $d.status -eq 'TERMINATED') { throw 'The pod of the receipt is not running under this name.' }
    if ($MaxHourly -gt 0 -and [decimal]$d.cost -gt $MaxHourly) { throw "Cost $($d.cost) USD/h is above the ceiling." }
    $old = @(Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" | Where-Object { $_.CommandLine -like '*pod.ps1*guard*' -and $_.CommandLine -like "*$Name*" })
    $new = [DateTimeOffset]::UtcNow.AddMinutes($Minutes)
    $state.terminate_by = $new.ToString('o')
    $state | ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
    foreach ($p in $old) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
    $guard = Start-Process -FilePath "$env:WINDIR\System32\WindowsPowerShell\v1.0\powershell.exe" -WindowStyle Hidden -PassThru -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', ('"' + $PSCommandPath + '"'), 'guard', '-Name', $Name)
    "extended: new deadline $($state.terminate_by) | old guards stopped: $($old.Count) | new guard process: $($guard.Id)"
    "from now at most $([math]::Round([decimal]$d.cost * $Minutes / 60, 2)) USD more at $($d.cost) USD/h"
    return
}

if ($Action -eq 'terminate') {
    Close-Pod $state
    $ok = $false
    foreach ($i in 1..8) { if (Test-Closed $state) { $ok = $true; break }; Start-Sleep -Seconds 5 }
    if ($ok) {
        @{ terminated_utc = [DateTimeOffset]::UtcNow.ToString('o'); verified = $true } | ConvertTo-Json | Set-Content -LiteralPath $released -Encoding utf8
        'terminated and verified: the pod no longer exists.'
    } else { 'termination requested but NOT verified yet: run `status` and `list`.' }
    return
}

# guard: wait for the deadline (or for a verified release), then terminate until RunPod confirms
$deadline = [DateTimeOffset]::Parse($state.terminate_by)
while ([DateTimeOffset]::UtcNow -lt $deadline) {
    if (Test-Path -LiteralPath $released) { return }
    Start-Sleep -Seconds 25
}
for (; ; ) {
    try {
        Close-Pod $state
        if (Test-Closed $state) {
            @{ terminated_utc = [DateTimeOffset]::UtcNow.ToString('o'); verified = $true; by = 'guard' } | ConvertTo-Json | Set-Content -LiteralPath $released -Encoding utf8
            return
        }
    } catch { Add-Content -LiteralPath (Join-Path $run 'guard.log') -Value "$([DateTimeOffset]::UtcNow.ToString('o')) termination retry" }
    Start-Sleep -Seconds 15
}
