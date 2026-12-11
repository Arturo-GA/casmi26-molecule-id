param([string]$t)
# Chunked resumable upload to pod <t>, then start its replay (nohup) only if every chunk arrived.
$py = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\python.exe'
$E = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp100'
Set-Location $E
$out = & $py -B upload_chunks.py $t 2>&1
$out | Select-Object -Last 3
if (-not ("$out" -match "$t ALL_OK")) { "NOT STARTED $t"; exit 1 }
$c = (Get-Content "$E\runpod\sshcmd_$t.txt").Trim()
cmd /c "cd /d $E\pod3 && tar -cf - run100_$t.ipynb run_pod3.sh | $c ""mkdir -p /root/run && tar -xf - -C /root/run && sed -i 's/\r$//' /root/run/run_pod3.sh && rm -f /root/run/DONE /tmp/pub/DONE && du -sh /kaggle/input && (nohup bash /root/run/run_pod3.sh $t > /root/run/pod3.out 2>&1 < /dev/null &) && sleep 3 && pgrep -fa nbconvert | head -1"""
"STARTED $t $([DateTime]::UtcNow.ToString('HH:mm'))"
