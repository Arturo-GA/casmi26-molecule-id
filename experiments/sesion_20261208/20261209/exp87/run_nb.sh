#!/bin/bash
# usage: run_nb.sh NOTEBOOK.ipynb WORKDIR HOURS [extra -v mounts...]
set -u
NB="$1"; WORK="$2"; HRS="$3"; shift 3
IMG=gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf
mkdir -p "$WORK/working" "$WORK/tmp"
cp "$NB" "$WORK/run.ipynb"
timeout "${HRS}h" docker run --rm --gpus all --shm-size=16g \
  -v /mnt/c/casmi_data:/kaggle/input:ro "$@" \
  -v "$WORK/working":/kaggle/working -v "$WORK/tmp":/kaggle/tmp -v "$WORK":/run_dir \
  -w /kaggle/working -e KAGGLE_KERNEL_RUN_TYPE=Batch -e KAGGLE_IS_COMPETITION_RERUN= \
  "$IMG" bash -lc "jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output /run_dir/executed.ipynb /run_dir/run.ipynb" \
  > "$WORK/run.log" 2>&1
echo "exit=$?" >> "$WORK/run.log"
