#!/bin/bash
# FRIGID-BENCH / MIST: list the public MIST record on Zenodo and pack the source files needed to write the featuriser.
curl -s https://zenodo.org/api/records/23303289 > /tmp/zen.json
python3 - <<'EOF'
import json
j = json.load(open('/tmp/zen.json'))
print(j.get('metadata', {}).get('title'))
print(j.get('metadata', {}).get('license'))
for f in j.get('files', []):
    print(f['key'], f['size'], f.get('links', {}).get('self'))
EOF
cd /workspace/frigid/FRIGID
wc -l src/mist/models/checkpoint.py src/mist/utils/*.py src/mist/data/*.py scripts/benchmark_spec2mol.py src/mist/models/scaled/*.py configs/*.yaml tests/*.py 2>/dev/null
tar -czf /workspace/mist_src.tgz src/mist scripts/benchmark_spec2mol.py configs tests README.md src/dlm/utils 2>/dev/null
ls -la /workspace/mist_src.tgz
