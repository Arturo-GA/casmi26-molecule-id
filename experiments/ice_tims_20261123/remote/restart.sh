#!/bin/bash
# The dataset's import shim fakes matplotlib when it is missing, and torchmetrics then asks for matplotlib.axes.
# Kaggle's image ships the real libraries, so install them here too.
pip install -q --root-user-action=ignore --break-system-packages matplotlib seaborn h5py multiprocess scipy 2>&1 | tail -n 2
python -c "import matplotlib.axes, seaborn, h5py, multiprocess; print('plot libs ok')"
rm -rf /workspace/out/* /workspace/results.tgz
nohup bash /workspace/queue.sh > /workspace/logs/queue.log 2>&1 < /dev/null &
echo queue restarted
