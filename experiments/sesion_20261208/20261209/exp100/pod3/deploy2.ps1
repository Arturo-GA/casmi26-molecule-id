# EXP101 P-10b deploy, take 2 (the first script passed the function's log lines as the ssh command).
# Pods e160nk (5zsa454hwjvfia) and lib085 (dbb5t89ptvjo0g) already exist; lib080 is launched when lib085 has ssh.
$ErrorActionPreference = 'Continue'
$py = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe'
$E = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp100'
$env:POD_BUDGET = '7.0'
function Set-Pod($t) { $env:POD_NAME = "casmi26-exp101-$t"; $env:POD_RECEIPT = "pod_p10b_$t.json"; $env:SSHCMD_FILE = "sshcmd_$t.txt" }
function Wait-Ssh($t) {
  Set-Pod $t; Set-Location "$E\runpod"; $t0 = Get-Date
  while (((Get-Date) - $t0).TotalMinutes -lt 60) {
    $s = & $py -B pod_ctl.py status 2>&1 | Select-Object -First 1
    if ("$s" -match 'ssh_ready=True') { break }; Start-Sleep 45 }
  $c = & $py -B pod_ctl.py sshcmd 2>&1
  if ("$c" -match '^ssh ') { Set-Content -Path "$E\runpod\sshcmd_$t.txt" -Value "$c" -Encoding ascii }
  $a = (Get-Content "$E\runpod\sshcmd_$t.txt") -split ' '
  for ($i = 0; $i -lt 12; $i++) { $r = & $a[0] $a[1..($a.Length-1)] 'echo ok' 2>&1; if ("$r" -match 'ok') { break }; Start-Sleep 20 }
  Write-Host "ssh $t ready $([DateTime]::UtcNow.ToString('HH:mm'))"
}
function Send-Data($t) {
  Set-Pod $t; Set-Location $E
  foreach ($s in 1, 2, 3, 4, 5) {
    for ($k = 0; $k -lt 4; $k++) {
      & $py -B upload.py $s *> "$E\pod3\upload_${t}_$s.log"
      $ok = Select-String -Path "$E\pod3\upload_${t}_$s.log" -Pattern "stream $s rc=0" -Quiet
      Write-Host "upload $t stream $s try $k ok=$ok $([DateTime]::UtcNow.ToString('HH:mm'))"
      if ($ok) { break }; Start-Sleep 20
    }
  }
}
function Start-Run($t) {
  $c = (Get-Content "$E\runpod\sshcmd_$t.txt").Trim()
  cmd /c "cd /d $E\pod3 && tar -cf - run100_$t.ipynb run_pod3.sh | $c ""mkdir -p /root/run && tar -xf - -C /root/run && sed -i 's/\r$//' /root/run/run_pod3.sh && du -sh /kaggle/input && (nohup bash /root/run/run_pod3.sh $t > /root/run/pod3.out 2>&1 < /dev/null &) && sleep 3 && pgrep -fa nbconvert | head -1"""
  Write-Host "STARTED $t $([DateTime]::UtcNow.ToString('HH:mm'))"
}
Wait-Ssh 'e160nk'; Send-Data 'e160nk'; Start-Run 'e160nk'
Wait-Ssh 'lib085'
Set-Pod 'lib080'; Set-Location "$E\runpod"; & $py -B pod_ctl.py launch 2>&1 | Select-Object -Last 1; Write-Host "launched lib080 $([DateTime]::UtcNow.ToString('HH:mm'))"
Send-Data 'lib085'; Start-Run 'lib085'
Wait-Ssh 'lib080'; Send-Data 'lib080'; Start-Run 'lib080'
Write-Host "ALL DEPLOYED $([DateTime]::UtcNow.ToString('HH:mm'))"
