# EXP101 P-10b: three pods, staggered so the PC uploads one at a time (~35 min each): launch A; when A has ssh,
# launch B and upload/start A; when B has ssh, launch C and upload/start B; then C. Each pod: own receipt, own
# sshcmd file, self-delete timer at POD_BUDGET / rate - 10 min (7.0 USD -> ~7.7 h).
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe'
$E = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp100'
$TAGS = @('e160nk', 'lib085', 'lib080')
$env:POD_BUDGET = '7.0'
function Set-Pod($t) { $env:POD_NAME = "casmi26-exp101-$t"; $env:POD_RECEIPT = "pod_p10b_$t.json"; $env:SSHCMD_FILE = "sshcmd_$t.txt" }
function Start-Pod($t) { Set-Pod $t; Set-Location "$E\runpod"; & $py -B pod_ctl.py launch 2>&1 | Select-Object -Last 2; "launched $t $([DateTime]::UtcNow.ToString('HH:mm'))" }
function Wait-Ssh($t) {
  Set-Pod $t; Set-Location "$E\runpod"; $t0 = Get-Date
  while (((Get-Date) - $t0).TotalMinutes -lt 60) {
    $s = & $py -B pod_ctl.py status 2>&1 | Select-Object -First 1
    if ("$s" -match 'ssh_ready=True') { break }; Start-Sleep 45 }
  $c = & $py -B pod_ctl.py sshcmd 2>&1
  if ("$c" -notmatch '^ssh ') { "NO SSH $t : $c"; return $null }
  Set-Content -Path "$E\runpod\sshcmd_$t.txt" -Value "$c" -Encoding ascii
  $a = "$c" -split ' '
  for ($i = 0; $i -lt 12; $i++) { $r = & $a[0] $a[1..($a.Length-1)] 'echo ok' 2>&1; if ("$r" -match 'ok') { break }; Start-Sleep 20 }
  "ssh $t ready $([DateTime]::UtcNow.ToString('HH:mm'))"; return "$c"
}
function Send-Run($t, $c) {
  Set-Pod $t; Set-Location $E
  & $py -B upload.py 1 2 3 4 5 *> "$E\pod3\upload_$t.log"
  "upload $t done $([DateTime]::UtcNow.ToString('HH:mm')): $((Get-Content "$E\pod3\upload_$t.log" | Select-String 'rc=') -join ' ; ')"
  cmd /c "cd /d $E\pod3 && tar -cf - run100_$t.ipynb run_pod3.sh | $c ""mkdir -p /root/run && tar -xf - -C /root/run && sed -i 's/\r$//' /root/run/run_pod3.sh && du -sh /kaggle/input && (nohup bash /root/run/run_pod3.sh $t > /root/run/pod3.out 2>&1 < /dev/null &) && sleep 3 && pgrep -fa nbconvert | head -1"""
  "STARTED $t $([DateTime]::UtcNow.ToString('HH:mm'))"
}
Start-Pod $TAGS[0]
$cA = Wait-Ssh $TAGS[0]
Start-Pod $TAGS[1]
if ($cA) { Send-Run $TAGS[0] $cA }
$cB = Wait-Ssh $TAGS[1]
Start-Pod $TAGS[2]
if ($cB) { Send-Run $TAGS[1] $cB }
$cC = Wait-Ssh $TAGS[2]
if ($cC) { Send-Run $TAGS[2] $cC }
"ALL DEPLOYED $([DateTime]::UtcNow.ToString('HH:mm'))"
