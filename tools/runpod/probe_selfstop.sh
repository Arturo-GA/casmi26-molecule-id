#!/bin/bash
# Does this pod carry what an in-pod dead-man switch needs? Prints variable NAMES only, never values.
echo "runpodctl on PATH: $(command -v runpodctl || echo no)"
ls /usr/local/bin /usr/bin 2>/dev/null | grep -i runpod | head -n 5
echo "RUNPOD_* names in this shell: $(env | grep -o '^RUNPOD_[A-Z_]*' | sort | tr '\n' ' ')"
echo "RUNPOD_* names of the container's first process: $(tr '\0' '\n' < /proc/1/environ 2>/dev/null | grep -o '^RUNPOD_[A-Z_]*' | sort | tr '\n' ' ')"
echo "first process: $(tr '\0' ' ' < /proc/1/cmdline | cut -c1-120)"
