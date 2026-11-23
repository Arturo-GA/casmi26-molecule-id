#!/bin/bash
# ICE-FT: give up the un-tuned reference job of the isomer bench (49 min on the shared GPU) so the FRIGID generation
# of addendum C can start now. The finished job (own8) stays; the end mark is written by hand and says so.
for p in $(pgrep -f '^bash /workspace/eval_sets.sh'); do kill "$p" 2>/dev/null; done
sleep 1
for p in $(pgrep -f 'kag/ice_rerank.py'); do kill "$p" 2>/dev/null; done
sleep 3
echo "EVAL_DONE $(date -u +%H:%M:%S) (job I_untuned stopped by hand: not run)" >> /workspace/logs/eval.log
tar -czf /workspace/eval_results.tgz -C /workspace --exclude=work out logs/I_own8.log logs/eval.log 2>/dev/null
ls -la /workspace/eval_results.tgz | awk '{print $5}'
ps -eo pid,etimes,args | grep -E 'eval_sets|ice_rerank|train_inten|frigid_gen|frigid_mistft' | grep -v grep | cut -c1-110
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
