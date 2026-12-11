# EXP101 V chain (Kaggle allows 2 GPU batch sessions): c05 completes -> submit it, push vt_all; fill12 completes ->
# push vt_c05_all; then submit vt_all and vt_c05_all as each completes. fill12 is not submitted (Q-1 proxy: ~ -0.001).
$k = 'C:\Users\MSI\Documents\Codex\Proyectos\casmi26-molecule-id\.venv\Scripts\kaggle.exe'
$K = 'C:\Users\MSI\Documents\KAGGLE\CASMI\exp101\kernels'
$C = 'enveda-CASMI26-molecule-id-mass-spectra'
function St($s) { "$(& $k kernels status jarturo/$s 2>&1)" }
function Log($m) { "$([DateTime]::UtcNow.ToString('MM-dd HH:mm')) $m" }
$todo = @{ 'casmi26-0532-vt-c05' = 'submit+push:vt_all'; 'casmi26-0532-vt-fill12' = 'push:vt_c05_all' }
$sub = @{ 'casmi26-0532-vt-all' = 'EXP101 V-all: 59637501 + VT on every molecule (no notrestpos stratum); Q-1 proxy best';
          'casmi26-0532-vt-c05-all' = 'EXP101 V-c05-all: 59637501 + VT on every molecule, c=0.5 c1=1.0' }
$msg_c05 = 'EXP101 V-a: 59637501 + VT stronger merge c=0.5 c1=1.0 (base 1.0/1.5)'
$pushed = @{}; $t0 = Get-Date
while (((Get-Date) - $t0).TotalHours -lt 14) {
  foreach ($s in @($todo.Keys)) {
    $x = St $s
    if ($x -match 'COMPLETE|ERROR|CANCEL') {
      Log "$s -> $x"
      $a = $todo[$s]
      if ($a -match 'submit' -and $x -match 'COMPLETE') { & $k competitions submit $C -k jarturo/$s -v 1 -f submission.csv -m $msg_c05 2>&1; Log "SUBMITTED $s" }
      $v = ($a -split ':')[1]
      for ($i = 0; $i -lt 10; $i++) { $r = "$(& $k kernels push -p "$K\$v" 2>&1)"; Log "push $v : $r"; if ($r -match 'successfully') { break }; Start-Sleep 120 }
      $todo.Remove($s)
    }
  }
  foreach ($s in @($sub.Keys)) {
    $x = St $s
    if ($x -match 'COMPLETE') { & $k competitions submit $C -k jarturo/$s -v 1 -f submission.csv -m $sub[$s] 2>&1; Log "SUBMITTED $s"; $sub.Remove($s) }
    elseif ($x -match 'ERROR|CANCEL') { Log "FAILED $s $x"; $sub.Remove($s) }
  }
  if ($todo.Count -eq 0 -and $sub.Count -eq 0) { Log 'CHAIN DONE'; break }
  Start-Sleep 180
}
