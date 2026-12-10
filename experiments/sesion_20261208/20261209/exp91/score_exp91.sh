#!/bin/bash
# EXP91: after the chain (DONE), score the Exp64 / .531 lists with A and with the public checkpoint Z (negative spectra).
W=/workspace/c0; IN=$W/in; PY=/workspace/ms-pred/.venv/bin/python; PKG=$IN/casmi26-glacier; Z=$PKG/ckpt/glacier.pt
for i in $(seq 1 1100); do [ -f $W/markers/DONE ] || [ -f $W/markers/CHAIN_STOPPED ] && break; sleep 10; done
mkdir -p $W/io/scores
CKS="Z:$Z"; [ -s $W/runs/A/runner.pt ] && CKS="A:$W/runs/A/runner.pt $CKS"
for ck in $CKS; do n=${ck%%:*}; f=${ck#*:}
  for p in p63 np92 p294; do
    timeout 2400 $PY $IN/gl_runner_neg.py $PKG $IN/score_in/runner_${p}_neg.json $W/io/scores/${n}_${p}.json --site none --device cuda --ckpt $f --threads 4 \
      > $W/logs/score_${n}_${p}.log 2>&1 || echo "score $n $p failed" >> $W/logs/chain.log
  done
done
date -u +%FT%TZ > $W/markers/SCORED; echo "$(date -u +%H:%M:%S) scored" >> $W/logs/chain.log
