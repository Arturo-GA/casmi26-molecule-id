#!/bin/sh
# Runs P1 training configurations one after another on the local GPU.
# usage: sh run_queue.sh "NAME|ENV=VAL ENV=VAL ..." ["NAME|..." ...]
cd "$(dirname "$0")/../.." || exit 1
export PYTHONIOENCODING=utf-8
for item in "$@"; do
  name=${item%%|*}
  envs=${item#*|}
  echo "=== $(date -u +%H:%M:%S) start $name ($envs)"
  env PM_NAME="$name" $envs .cache/casmi-gpu/Scripts/python.exe -I -B experiments/exactmass_prod_20261121/p1_train.py \
    > "experiments/exactmass_prod_20261121/results/$name.log" 2>&1
  echo "=== $(date -u +%H:%M:%S) end $name exit $?"
  grep "BENCH" "experiments/exactmass_prod_20261121/results/$name.log"
done
