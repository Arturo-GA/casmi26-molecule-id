"""Shared local assets for the FRIGID decoder."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / "upstream_frigid"
TOKENIZER = HERE / "tokenizer"
ATOMS = ("C", "H", "N", "O", "F", "S", "P", "Cl", "Br", "I", "B", "Si", "Se", "As", "Al",
         "Sn", "Li", "Na", "K", "Mg", "Ca", "Fe", "Zn", "Cu", "Mn", "Co", "Ni", "Pt", "Pd", "Au")
ELEMENT = re.compile(r"([A-Z][a-z]?)(\d*)")
UPSTREAM_REVISION = "5adba44b643e444b5b28e54645ce8dde11df2437"


def configure():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    head = (UPSTREAM / ".git/HEAD").read_text(encoding="utf-8").strip()
    revision = (UPSTREAM / ".git" / head.removeprefix("ref: ")).read_text(
        encoding="utf-8").strip() if head.startswith("ref: ") else head
    if revision != UPSTREAM_REVISION:
        raise ValueError(f"Unexpected upstream FRIGID revision: {revision}")
    for path in (UPSTREAM / "src", HERE / "site"):
        entry = str(path)
        if entry not in sys.path:
            sys.path.insert(0, entry)


def digest(path, algorithm="sha256"):
    with path.open("rb") as handle:
        return file_digest(handle, algorithm).hexdigest()


def formula_counts(value):
    matches = list(ELEMENT.finditer(value))
    if not matches or "".join(m.group() for m in matches) != value:
        return None
    by_atom = {}
    for match in matches:
        atom, digits = match.groups()
        number = int(digits) if digits else 1
        if atom not in ATOMS or atom in by_atom or number <= 0:
            return None
        by_atom[atom] = number
    return tuple(by_atom.get(atom, 0) for atom in ATOMS)


def tokenizer():
    from safe.tokenizer import SAFETokenizer

    receipt = json.loads((TOKENIZER / "receipt.json").read_bytes())
    assert receipt["repo"] == "datamol-io/safe-gpt"
    for name, sha in receipt["files"].items():
        assert digest(TOKENIZER / name) == sha
    tokens = SAFETokenizer.from_pretrained(str(TOKENIZER / "tokenizer.json"), local_files_only=True).get_pretrained()
    tokens.add_tokens(["<", ">"])
    return tokens
