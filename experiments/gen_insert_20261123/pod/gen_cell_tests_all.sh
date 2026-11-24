#!/bin/bash
# GEN-INSERT: the three rehearsals of the notebook cell, one after another.
#   A  the rule proposed for the probe (gate 0.7, insert or move up, at most 30 heavy atoms), 32 samples, while the
#      cell believes there are TWO GPUs: the second process finds none, ends with code 3 and its rows must be re-run
#      on the first GPU;
#   B  the same rule with a budget of 150 s: only part of the rows is generated and merged, the rest stay as they were;
#   C  64 samples, plain insertion at gate 0.5 (the rule the protocol chose), one GPU.
L=/workspace/logs/gen_cell_tests_all.log
: > $L
RULE="0.7, 32, 'sim', True, 30, None" FAKE_GPUS=2 bash /workspace/gins_in/gen_cell_test.sh A 24 >> $L 2>&1
RULE="0.7, 32, 'sim', True, 30, None" BUDGET=150 bash /workspace/gins_in/gen_cell_test.sh B 60 >> $L 2>&1
RULE="0.5, 64, 'sim', False, 0, None" bash /workspace/gins_in/gen_cell_test.sh C 24 >> $L 2>&1
echo ALL_CELL_TESTS_END >> $L
