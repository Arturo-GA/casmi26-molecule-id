#!/bin/bash
# GEN-INSERT: run the notebook cell end to end in the Kaggle-like environment of kg_env.sh (Python 3.13, the same wheel
# versions, the datasets' folder layouts, tokenizer snapshot files empty). Inputs: the spectra of panel R as the
# "test" and the real lists of the public base, the first N as they are and the rest cut to one candidate (the way the
# commit run leaves the molecules it does not rank).
#   bash /workspace/gins_in/gen_cell_test.sh TAG [N_LISTS=24]
# Environment: BUDGET (rewrites GEN_BUDGET_S), RULE (rewrites the rule line, e.g. "0.7, 32, 'sim', True, 30, None"),
# FAKE_GPUS (pretends the machine has that many GPUs, to exercise the path where a process finds no GPU).
KG=/workspace/kg
PY=$KG/env/bin/python
TAG=${1:-t}
N=${2:-24}
W=$KG/working_$TAG
rm -rf $W && mkdir -p $W $KG/input/enveda-casmi26-molecule-id-mass-spectra
cp /workspace/gins_in/R_test.parquet $KG/input/enveda-casmi26-molecule-id-mass-spectra/test.parquet
$PY - "$N" "$W" <<'EOF'
import sys
import pandas as pd
n, w = int(sys.argv[1]), sys.argv[2]
d = pd.read_csv('/workspace/gins_in/R_sub.csv', dtype=str, keep_default_na=False)
d['smiles'] = [s if i < n else s.split(';')[0] for i, s in enumerate(d.smiles)]
d.to_csv(w + '/submission.csv', index=False)
d.to_csv(w + '/input_copy.csv', index=False)
print('lists', len(d), '| with more than one candidate', int((d.smiles.str.count(';') > 0).sum()))
EOF
cp /workspace/gins_in/gen_cell_built.py $KG/gen_cell_$TAG.py
[ -n "${BUDGET:-}" ] && sed -i -e "s/^GEN_BUDGET_S, GEN_DEADLINE_H = .*/GEN_BUDGET_S, GEN_DEADLINE_H = $BUDGET, 8.0/" $KG/gen_cell_$TAG.py
[ -n "${RULE:-}" ] && sed -i -e "s/^GEN_TAU, GEN_SAMPLES, GEN_ORDER, GEN_PROMOTE, GEN_MAX_HEAVY, GEN_MARGIN = .*/GEN_TAU, GEN_SAMPLES, GEN_ORDER, GEN_PROMOTE, GEN_MAX_HEAVY, GEN_MARGIN = $RULE/" $KG/gen_cell_$TAG.py
[ -n "${FAKE_GPUS:-}" ] && sed -i -e "s/^    _gngpu = int(_gtorch.cuda.device_count()) if _gdev == 'cuda' else 0/    _gngpu = $FAKE_GPUS/" $KG/gen_cell_$TAG.py
grep -n "^GEN_TAU\|^GEN_BUDGET_S\|^    _gngpu = " $KG/gen_cell_$TAG.py | cut -c1-160
cd $KG && MIST_WORKING_DIR=$W MIST_INPUT_DIR=$KG/input $PY gen_cell_$TAG.py 2>&1 | grep -v Warning | tail -n 3 | cut -c1-1500
cmp -s $W/submission.csv $W/input_copy.csv && echo "submission.csv identical to its input" || echo "submission.csv changed"
ls -la $W | awk '{print $5, $9}' | grep -v "^0 \."
for f in $W/gen_worker_*.log; do echo "--- $(basename $f)"; tail -n 4 $f | cut -c1-300; done
cd $W && tar -czf /workspace/kg_out_$TAG.tgz submission.csv submission_pre_gen.csv gen_insert_out.jsonl gen_insert_report.json gen_worker_*.log 2>/dev/null
echo "GEN_CELL_TEST_END $TAG"
