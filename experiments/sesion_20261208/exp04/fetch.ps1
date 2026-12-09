param([string[]]$Names)

$ErrorActionPreference = 'Stop'
$source = 'https://zenodo.org/api/records/21105617/files'
$output = Join-Path $PSScriptRoot 'data'
New-Item -ItemType Directory -Force -Path $output | Out-Null
$hashes = [ordered]@{
    '20241003_nihnp_neg_msn.mgf' = '5efe6a20725fa6f8d5940e73e5a8c05a'
    '20241003_nihnp_pos_msn.mgf' = '225e72c9a70489a279762f20448cbfc2'
    '20250828_targetmol_hts_np_neg_msn.mgf' = '2891f986185c202756de454f3d1d4cb4'
    '20250828_targetmol_hts_np_pos_msn.mgf' = '954ff7dba644b12954724bc3d7be029d'
}
if (!$Names) { $Names = $hashes.Keys }

foreach ($name in $Names) {
    if (!$hashes.Contains($name)) { throw "Unknown MSnLib input $name" }
    $path = Join-Path $output $name
    if ((Test-Path -LiteralPath $path) -and ((Get-FileHash -LiteralPath $path -Algorithm MD5).Hash -eq $hashes[$name])) {
        Write-Output "Verified existing $name"
        continue
    }
    curl.exe -fLsS -C - --retry 2 --max-time 420 -o $path "$source/$name/content"
    if ($LASTEXITCODE -ne 0) { throw "Transfer interrupted for $name. Rerun to resume." }
    if ((Get-FileHash -LiteralPath $path -Algorithm MD5).Hash -ne $hashes[$name]) {
        throw "Zenodo MD5 mismatch for $name"
    }
    Write-Output "Verified $name"
}
