# EXP101 P-10b deploy: wait for ssh, write sshcmd.txt, upload inputs (5 streams), copy notebook + script, start nohup.
$ErrorActionPreference = 'Continue'
$env:POD_NAME = 'casmi26-exp101-e160nk'; $env:POD_BUDGET = '6.0'
$py = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe'
$E = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp100'
Set-Location "$E\runpod"
$t0 = Get-Date
while (((Get-Date) - $t0).TotalMinutes -lt 60) {
  $s = & $py -B pod_ctl.py status 2>&1 | Select-Object -First 1
  "$([DateTime]::UtcNow.ToString('HH:mm')) $s"
  if ("$s" -match 'ssh_ready=True') { break }
  Start-Sleep 60
}
$c = & $py -B pod_ctl.py sshcmd 2>&1
if ("$c" -notmatch '^ssh ') { "NO SSH: $c"; exit 1 }
Set-Content -Path "$E\runpod\sshcmd.txt" -Value "$c" -Encoding ascii
$a = "$c" -split ' '
for ($i = 0; $i -lt 10; $i++) { $r = & $a[0] $a[1..($a.Length-1)] 'echo ok' 2>&1; if ("$r" -match 'ok') { break }; Start-Sleep 30 }
"ssh: $r"
Set-Location $E
& $py -B upload.py 1 2 3 4 5 *> "$E\pod3\upload.log"
Get-Content "$E\pod3\upload.log" -Tail 6
$pre = "$c"
cmd /c "cd /d $E\pod3 && tar -cf - run100_e160nk.ipynb run_pod3.sh | $pre ""mkdir -p /root/run && tar -xf - -C /root/run && sed -i 's/\r$//' /root/run/run_pod3.sh && du -sh /kaggle/input && (nohup bash /root/run/run_pod3.sh > /root/run/pod3.out 2>&1 < /dev/null &) && sleep 3 && pgrep -fa nbconvert | head -1"""
"DEPLOYED $([DateTime]::UtcNow.ToString('HH:mm'))"
