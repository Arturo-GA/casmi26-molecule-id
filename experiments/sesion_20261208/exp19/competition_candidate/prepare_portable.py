"""Pin the Python 3.13 wheel and resolve mirrored Kaggle files by content."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import requests

HERE = Path(__file__).resolve().parent
HOME = HERE.parent.parent
SLUG = "jarturo/casmi26-iceberg-rdkit-2025-py313"
WHEEL = "rdkit-2025.3.6-cp313-cp313-manylinux_2_28_x86_64.whl"
EXPECTED = "8bb52f5fc9f1a93817264dffc0ac8b20cea71091f9b8a253ebd288aeae26032f"
V1 = "df3b2ff91aba4769726a5f098b614ce406964e11878e551f3dad172c53f72943"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def wheel():
    folder = HERE / "rdkit313_dataset"
    folder.mkdir(exist_ok=True)
    path = folder / WHEEL
    if not path.is_file():
        response = requests.get("https://pypi.org/pypi/rdkit/2025.3.6/json", timeout=30)
        response.raise_for_status()
        item, = (v for v in response.json()["urls"] if v["filename"] == WHEEL)
        assert item["digests"]["sha256"] == EXPECTED and item["url"].startswith("https://files.pythonhosted.org/")
        data = requests.get(item["url"], timeout=120)
        data.raise_for_status()
        assert len(data.content) == item["size"] and sha256(data.content).hexdigest() == EXPECTED
        path.write_bytes(data.content)
    assert digest(path) == EXPECTED
    write(folder / "dataset-metadata.json", dict(id=SLUG, title="CASMI26 ICEBERG RDKit 2025 Python 3.13",
          licenses=[{"name":"other"}], description="Unmodified RDKit 2025.3.6 CPython 3.13 manylinux x86_64 wheel from PyPI. RDKit is distributed under the BSD 3-Clause license. The distribution includes its license notices. Source https://pypi.org/project/rdkit/2025.3.6/ . SHA-256 " + EXPECTED))


def notebook():
    original = HERE / "kernel_head_tail"
    meta = read(original / "kernel-metadata.json")
    src = original / meta["code_file"]
    assert digest(src) == V1
    nb = read(src)
    v1 = nb["cells"][-1]["source"]
    runner_hash = read(HERE.parent / "run/inference_freeze.json")["files"]["exp01/competition_candidate/audit/ice_runner.py"]
    old = """def _fresh_one(root, name):
    paths = sorted(root.rglob(name))
    if len(paths) != 1:
        raise ValueError(f'Expected exactly one mounted file {name}, found {len(paths)}')
    return paths[0]"""
    new = """def _fresh_one(root, name):
    paths = sorted(root.rglob(name), key=lambda p: (len(p.parts), str(p)))
    for path in paths:
        if _fresh_digest(path) == _fresh_files_by_hash[name]:
            return path
    raise ValueError(f'No verified mounted file {name} among {len(paths)} candidates')"""
    constants = dict(ice_runner_hash=runner_hash)
    assert v1.count(old) == 1
    revised = v1.replace(old, new)
    pos = revised.index("if IS_RERUN and (not RUN_PIPELINE")
    lookup = "_fresh_files_by_hash = {'ice_runner.py': " + repr(runner_hash) + ", 'par_smiles.json': _fresh_structure_hashes['par_smiles.json'], 'casmi_isdb_lotus_v5.npz': _fresh_index_sha256}\n"
    # Validate the wheel before invoking the embedded original selector and frozen simulator.
    checkpoint = "    ice_package = _fresh_one(assets, 'ice_runner.py').parent"
    assert revised.count(checkpoint) == 1
    revised = revised[:pos] + lookup + revised[pos:]
    check = f"    if _fresh_sys.version_info[:2] == (3, 13):\n        found = list(assets.rglob({WHEEL!r}))\n        if not found or any(_fresh_digest(p) != {EXPECTED!r} for p in found):\n            raise ValueError('Unexpected Python 3.13 RDKit wheel')\n"
    revised = revised.replace(checkpoint, check + checkpoint)
    before_run = "        if rerun:\n            budget = min(budget"
    assert revised.count(before_run) == 1
    install_metric = """        abi = f'cp{_fresh_sys.version_info.major}{_fresh_sys.version_info.minor}'
        wheel_name = f'rdkit-2026.3.3-{abi}-{abi}-manylinux_2_28_x86_64.whl'
        metric_hashes = {'cp312': 'c69a40ad52a2489cf592d55b41f5f6fa482f028341c038f3ed7d6b46834d1d3d',
                         'cp313': '9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3'}
        official = [p for p in assets.rglob(wheel_name) if _fresh_digest(p) == metric_hashes[abi]]
        if not official:
            raise ValueError('Verified metric RDKit wheel missing')
        metric_site = stage / 'metric_site'
        _fresh_proc.run([_fresh_sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-index', '--no-deps',
                         '--target', str(metric_site), str(sorted(official)[0])], check=True, timeout=120, env=env)
        env.update(PYTHONPATH=str(metric_site), PYTHONNOUSERSITE='1')
"""
    revised = revised.replace(before_run, install_metric + before_run)
    compile(revised, "exp19_portable_v2.py", "exec")
    namespace = {}
    definitions = revised.split("if IS_RERUN and (not RUN_PIPELINE", 1)[0]
    exec(compile(definitions, "exp19_portable_definitions.py", "exec"), namespace)
    with TemporaryDirectory(dir=HERE) as directory:
        root = Path(directory)
        files = [root / "other" / "ice_runner.py", root / "direct" / "ice_runner.py",
                 root / "mirror" / "pkg" / "ice_runner.py"]
        original_runner = (HOME / "exp01/competition_candidate/audit/ice_runner.py").read_bytes()
        for path, content in zip(files, [b"different", original_runner, original_runner], strict=True):
            path.parent.mkdir(parents=True)
            path.write_bytes(content)
        assert namespace["_fresh_one"](root, "ice_runner.py") == files[1]
        files[1].write_bytes(b"other build")
        assert namespace["_fresh_one"](root, "ice_runner.py") == files[2]
    nb["cells"][-1]["source"] = revised
    out = HERE / "kernel_head_tail_v2"
    out.mkdir(exist_ok=True)
    meta["dataset_sources"].append(SLUG)
    write(out / meta["code_file"], nb)
    write(out / "kernel-metadata.json", meta)
    stamp = read(HERE / "build_receipt_head_tail.json")
    stamp.update(parent_notebook_sha256=V1, notebook_sha256=digest(out / meta["code_file"]),
                 metadata_sha256=digest(out / "kernel-metadata.json"), rdkit_py313_sha256=EXPECTED,
                 new_datasets=[*stamp["new_datasets"], SLUG], mounted_mirror_check=True, **constants)
    write(HERE / "build_receipt_head_tail_v2.json", stamp)
    assert read(out / meta["code_file"])["cells"][:-1] == read(src)["cells"][:-1]
    print(stamp["notebook_sha256"], flush=True)


if __name__ == "__main__":
    wheel()
    notebook()
