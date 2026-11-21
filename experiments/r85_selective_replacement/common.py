import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = HERE.parent / "r81_r82_parallel"
sys.path.insert(0, str(PREV))
from curate import R80, R80_CACHE, sha

CACHE = ROOT / ".cache/r85_selective"
CACHE.mkdir(exist_ok=True, parents=True)
OLD_CACHE = ROOT / ".cache/r81_r82"


def save(path, data):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_bytes())


def bucket(tag, value):
    return hashlib.sha256(f"{tag}|{value}".encode()).digest()[0]
