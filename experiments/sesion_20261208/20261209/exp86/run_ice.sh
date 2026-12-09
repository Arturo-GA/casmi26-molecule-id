#!/bin/bash
# Run ICEBERG (ice_runner.py from the public casmi26-iceberg dataset) on exp86/ice/in.json, local RTX, 3h cap.
IMG=gcr.io/kaggle-gpu-images/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf
W=/mnt/c/Users/MSI/Documents/KAGGLE/CASMI/exp86/ice
PKG=/kaggle/input/datasets/ahmedberatozer/casmi26-iceberg
timeout 3h docker run --rm --gpus all --shm-size=8g -v /mnt/c/casmi_data:/kaggle/input:ro -v "$W":/work -v /root/ice_site:/site \
  "$IMG" bash -lc "python $PKG/ice_runner.py $PKG /work/in.json /work/out.json --device cuda --site /site" > /root/ice_run.log 2>&1
echo "exit=$?" >> /root/ice_run.log
tail -5 /root/ice_run.log
