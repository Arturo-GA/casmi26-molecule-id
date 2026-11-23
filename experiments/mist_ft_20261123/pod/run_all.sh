#!/bin/bash
# MIST-FT chain: featurise -> smoke -> arm M (timsTOF + MassSpecGym) -> arm T (timsTOF only, same steps) ->
# fingerprints of every bench with the public checkpoint (Z) and both fine-tuned ones.
cd /workspace/mist
MSG=ref/x_msg_compact/data/compact/msg
INIT=ckpt/mist_msg_aug.ckpt
stage() { echo; echo "=== $1 ($(date -u +%H:%M:%S))"; }

stage "1 featurise"
if [ ! -f feat/FEAT_DONE ]; then
  python featurize.py --slim in/mist_slim.parquet --out feat --workers ${WORKERS:-32} > /workspace/logs/featurize.log 2>&1 && touch feat/FEAT_DONE
fi
grep -v Warning /workspace/logs/featurize.log | tail -n 4 | cut -c1-300
[ -f feat/FEAT_DONE ] || { echo STAGE1_FAILED; exit 1; }

stage "2 smoke"
python train_mist.py --feat feat --msg $MSG --init $INIT --out runs/smoke --smoke > /workspace/logs/train_smoke.log 2>&1 \
  || { tail -n 25 /workspace/logs/train_smoke.log | cut -c1-300; echo STAGE2_FAILED; exit 2; }
grep -E "rows:|agreement|TRAIN_DONE" /workspace/logs/train_smoke.log | cut -c1-400

stage "3 arm M (timsTOF + MassSpecGym)"
[ -f runs/M/summary.json ] || python train_mist.py --feat feat --msg $MSG --init $INIT --out runs/M --mix-msg 1 --epochs ${EPOCHS:-8} > /workspace/logs/train_M.log 2>&1
tail -n 1 /workspace/logs/train_M.log | cut -c1-200
[ -f runs/M/summary.json ] || { tail -n 25 /workspace/logs/train_M.log | cut -c1-300; echo STAGE3_FAILED; exit 3; }
TOTAL=$(python -c "import json; print(json.load(open('runs/M/summary.json'))['history'][-1]['step'])")
EVERY=$(python -c "import json; print(json.load(open('runs/M/summary.json'))['history'][1]['step'])")

stage "4 fingerprints of the benches: public checkpoint and arm M"
ARMS="Z M" bash bench_fp.sh

stage "5 arm T (timsTOF only, $TOTAL steps)"
[ -f runs/T/summary.json ] || python train_mist.py --feat feat --msg $MSG --init $INIT --out runs/T --mix-msg 0 --total-steps $TOTAL --eval-every $EVERY > /workspace/logs/train_T.log 2>&1
tail -n 1 /workspace/logs/train_T.log | cut -c1-200

stage "6 fingerprints of the benches: arm T"
ARMS="T" bash bench_fp.sh
echo MISTFT_DONE
