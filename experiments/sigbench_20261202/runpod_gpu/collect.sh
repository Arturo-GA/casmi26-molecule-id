#!/bin/bash
# Downloads the GPU-check outputs from the pod (tar stream) and verifies them.
# SHA256SUMS is written by pod_all.sh when the batch ends (DONE). The checks that ran after or next to the batch
# (diag_*, stress*, seed*, cell_sim*, CELL400) kept writing after that, so a fresh SHA256SUMS_ALL over every file is
# written on the pod right before the transfer. The link from the pod is slow (~40-200 KB/s), so SKIP can hold
# tar --exclude patterns (member names start with ./) for folders already downloaded and verified, or for large
# diagnostic duplicates left on the pod; their hashes stay listed in SHA256SUMS_ALL. Every downloaded file is checked
# against SHA256SUMS_ALL, the files not downloaded are listed, and the batch's own files (run folders, batch.log)
# are also checked against SHA256SUMS.
# Usage (repo root, Git Bash): [SKIP="./G40 ./stress/*.parquet"] bash experiments/sigbench_20261202/runpod_gpu/collect.sh [DEST]
set -euo pipefail
set -f
cd /c/Users/Arturo/Documents/casmi26
D=${1:-experiments/sigbench_20261202/data/runpod_gpu_v1}
SKIP=${SKIP:-}
SSH=$(.venv/Scripts/python.exe -B experiments/sigbench_20261202/runpod_gpu/pod_ctl.py sshcmd)
EXC=""
for p in $SKIP; do EXC="$EXC --exclude='$p'"; done
mkdir -p "$D"
$SSH "set -e; test -f /kaggle/working/gpucheck/DONE; cp /root/gpucheck/setup.out /root/gpucheck/setup.log /kaggle/working/gpucheck/ 2>/dev/null || true; cd /kaggle/working/gpucheck && find . -type f ! -name SHA256SUMS ! -name SHA256SUMS_ALL -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS_ALL && tar $EXC -cf - ." \
  | tar --no-same-owner -xf - -C "$D"
cd "$D"
sha256sum -c --quiet --ignore-missing SHA256SUMS_ALL
total=$(wc -l < SHA256SUMS_ALL)
missing=$(awk '{print $2}' SHA256SUMS_ALL | while read -r f; do [ -f "$f" ] || echo "$f"; done)
nmiss=$(printf '%s' "$missing" | grep -c . || true)
echo "collect VERIFIED: $((total - nmiss)) of $total files present and equal to SHA256SUMS_ALL in $D"
[ "$nmiss" -gt 0 ] && { echo "left on the pod (hash kept in SHA256SUMS_ALL):"; printf '%s\n' "$missing" | sed 's/^/  /'; }
# pod_all.sh writes SHA256SUMS just before appending its final "done" line to batch.log: check batch.log without it
X='  \./(diag_|stress|seed|cell_sim|CELL400|G400dl|batch\.log)'
grep -v -E "$X" SHA256SUMS | sha256sum -c --quiet - \
  && echo "batch SHA256SUMS VERIFIED: $(grep -c -v -E "$X" SHA256SUMS) files"
[ "$(head -n -1 batch.log | sha256sum | cut -d' ' -f1)" = "$(grep '  ./batch.log$' SHA256SUMS | cut -d' ' -f1)" ] \
  && echo "batch.log VERIFIED against SHA256SUMS without its final done line"
