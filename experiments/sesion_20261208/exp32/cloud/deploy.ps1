param([Parameter(Mandatory)][string]$Ctl)

$ErrorActionPreference = 'Stop'
$runName = 'casmi-flare-exp32-' + [guid]::NewGuid().ToString('N').Substring(0, 10)
$keyFolder = Join-Path ([IO.Path]::GetTempPath()) $runName
$keyFile = Join-Path $keyFolder 'transport'
$lease = Join-Path $PSScriptRoot 'lease.json'
$finish = Join-Path $PSScriptRoot 'finish.request'
$receipt = Join-Path $PSScriptRoot 'cloud-result.json'
$createResponse = $null
$pod = $null
$deadline = [DateTimeOffset]::UtcNow.AddMinutes(55)

function Finish-Pod([string]$Id) {
    for ($attempt = 0; $attempt -lt 5; $attempt++) {
        $null = & $Ctl pod delete $Id 2>&1
        $deleted = $LASTEXITCODE -eq 0
        $fresh = & $Ctl pod get $Id 2>&1
        if ($LASTEXITCODE -ne 0 -and "$fresh" -match 'not.found|404') { return 'confirmed_absent' }
        if ($deleted -and $LASTEXITCODE -eq 0 -and "$fresh" -match '"(?:runtimeStatus|desiredStatus)"\s*:\s*"terminated"') {
            return 'confirmed_terminated'
        }
        Start-Sleep -Seconds 5
    }
    return 'requires_cleanup'
}

try {
    New-Item -ItemType Directory -Path $keyFolder | Out-Null
    & ssh-keygen -q -t ed25519 -N '' -C $runName -f $keyFile
    if ($LASTEXITCODE -ne 0) { throw 'Could not generate the ephemeral SSH key' }
    $publicKey = (Get-Content -Raw -LiteralPath "$keyFile.pub").Trim()
    $podEnv = @{ FLARE_SSH_PUBKEY = $publicKey } | ConvertTo-Json -Compress
    $startCode = Get-Content -Raw -LiteralPath (Join-Path $PSScriptRoot 'bootstrap.sh')
    $payload = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($startCode.Replace("`r`n", "`n")))
    $dockerCommand = "/bin/bash -lc 'echo $payload | base64 -d | bash'"
    $deadline = [DateTimeOffset]::UtcNow.AddMinutes(55)
    $createResponse = & $Ctl pod create --name $runName --cloud-type SECURE --gpu-id 'NVIDIA RTX A4000' `
        --gpu-count 1 --container-disk-in-gb 10 --volume-in-gb=0 --ports '22/tcp' --ssh=false `
        --image 'python:3.11-slim-bookworm' --env $podEnv --docker-args $dockerCommand 2>&1
    $createExit = $LASTEXITCODE
    $created = $createResponse | Out-String | ConvertFrom-Json
    if ($createExit -eq 0) {
        $pod = $created.id
    } else {
        $errorMessage = "$($created.error)" -replace '(?i)rpa_[a-z0-9_-]+', '[redacted]'
        [pscustomobject]@{ name = $runName; status = $created.status; code = $created.code; error = $errorMessage } |
            ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath $receipt
        if ($created.code -eq 'network_error' -or $created.status -ge 500) {
            $matching = & $Ctl pod list --all --name $runName 2>&1 | Out-String | ConvertFrom-Json
            $pod = ($matching | Where-Object name -eq $runName | Select-Object -First 1).id
        }
        throw "RunPod create returned $($created.status): $errorMessage"
    }
    if ($pod -notmatch '^[a-z0-9]+$') { throw 'Create returned no usable Pod ID' }
    $price = $created.costPerHr
    if ($null -ne $price -and [double]$price -gt 0.25) { throw "Unexpected compute price: $price per hour" }
    if ($created.volumeInGb -gt 0 -or $created.networkVolumeId) { throw 'Unexpected attached volume' }
    if ($created.gpu -and $created.gpu.id -and $created.gpu.id -ne 'NVIDIA RTX A4000') { throw 'Unexpected GPU model' }
    $leaseData = [pscustomobject]@{ id = $pod; name = $runName; cleanup_utc = $deadline.ToString('o'); cost_per_hr = $price;
                                  volume_gb = $created.volumeInGb; container_gb = $created.containerDiskInGb }
    $leaseData | ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath $lease
    $leaseData | ConvertTo-Json -Compress | Write-Output
    while ([DateTimeOffset]::UtcNow -lt $deadline) {
        if ((Test-Path -LiteralPath $finish) -and (Get-Content -Raw -LiteralPath $finish).Trim() -eq $pod) { break }
        Start-Sleep -Seconds 5
    }
} finally {
    if ($pod -and $pod -match '^[a-z0-9]+$') {
        $outcome = Finish-Pod $pod
        [pscustomobject]@{ id = $pod; name = $runName; cleanup = $outcome; time_utc = [DateTimeOffset]::UtcNow.ToString('o') } |
            ConvertTo-Json | Set-Content -Encoding utf8 -LiteralPath $receipt
        Write-Output $outcome
    }
    foreach ($item in @($keyFile, "$keyFile.pub", (Join-Path $keyFolder 'known_hosts'))) {
        if (Test-Path -LiteralPath $item) { Remove-Item -LiteralPath $item -Force }
    }
    if (Test-Path -LiteralPath $keyFolder) { Remove-Item -LiteralPath $keyFolder }
}
