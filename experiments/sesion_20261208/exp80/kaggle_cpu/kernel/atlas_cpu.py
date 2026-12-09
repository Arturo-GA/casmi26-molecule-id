"""Resume a private external-panel experiment on a finite Kaggle CPU instance."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_receipt(source, target):
    with source.open("rb") as inf, target.with_suffix(".tmp").open("wb") as outf:
        shutil.copyfileobj(inf, outf)
    target.with_suffix(".tmp").replace(target)


def ensure_metric(inputs, scratch):
    from importlib.metadata import PackageNotFoundError, version
    try:
        installed = version("rdkit")
    except PackageNotFoundError:
        installed = ""
    if installed not in {"2026.03.3", "2026.3.3"}:
        tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        wheels = sorted(inputs.rglob(f"rdkit-2026.3.3-{tag}-{tag}-*.whl"))
        if wheels and tag == "cp313":
            assert digest(wheels[0]) == "9a21f96d92c434c32a4c0d1cc6ebde5f0e57ddbbf24cbfbfd085a3a80e1ceab3"
        target = scratch / "metric"
        subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-deps",
                        "--target", str(target), str(wheels[0]) if wheels else "rdkit==2026.3.3"],
                       check=True, timeout=180)
        sys.path.insert(0, str(target))
    import rdkit
    assert rdkit.__version__ == "2026.03.3", rdkit.__version__


def main():
    inputs = Path("/kaggle/input")
    out = Path("/kaggle/working")
    snapshot, = inputs.rglob("exp80-snapshot.bin")
    meta = json.loads(snapshot.with_name("transfer.json").read_bytes())
    assert digest(snapshot) == meta["sha256"]
    print("CPU checkpoint verified", meta, flush=True)
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", NUMBA_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with tempfile.TemporaryDirectory(prefix="exp80_") as tmp:
        root = Path(tmp)
        ensure_metric(inputs, root)
        with zipfile.ZipFile(snapshot) as z:
            z.extractall(root)
        os.environ["NUMBA_CACHE_DIR"] = str(root / "jit")
        os.environ["MPLCONFIGDIR"] = str(root / "mpl")
        os.chdir(root)
        tools_dirs = sorted({f.parent for name in ("metric_key.py", "sim_core.py") for f in root.rglob(name)})
        sys.path[:0] = [str(root / "exp80"), *map(str, tools_dirs)]
        import run as atlas
        assert atlas.HERE == root / "exp80"
        folder = atlas.HERE
        checkpoint = atlas.cohort()
        seal = atlas.first.sha(folder / "cohort_freeze.json")
        assert seal == meta["cohort_sha256"]
        models = ("iceberg", "glacier")
        dirs = {m: folder / ("ranks_" + m) for m in models}
        for d in dirs.values():
            shutil.copytree(d, out / d.name, dirs_exist_ok=True)
        prior = {m: {f.stem for f in d.glob("*.json")} for m,d in dirs.items()}
        already_done = len(set.intersection(*prior.values()))
        assert already_done == meta["complete_windows"]
        print("RESUMED", already_done, "of 197 paired windows", flush=True)
        original = atlas.window
        def window(model, pair, records, frames, cache, budget, until, cohort_hash):
            record = original(model, pair, records, frames, cache, budget, until, cohort_hash)
            stem = "_".join(pair)
            source = dirs[model] / (stem + ".json")
            if stem not in prior[model]:
                copy_receipt(source, out / dirs[model].name / source.name)
                print("REMOTE_WINDOW", model, stem, "available", record["available"],
                      "rows", len(record["rows"]), flush=True)
            # The ranked receipt and source digest persist. Only the temporary MGF is reclaimed.
            mgf = cache / (model + "_" + stem + ".mgf")
            if mgf.is_file():
                mgf.unlink()
                mgf.with_suffix(".json").unlink(missing_ok=True)
            return record
        atlas.window = window
        save = atlas.write
        def write(path, value):
            save(path, value)
            if path.name == "progress.json":
                copy_receipt(path, out / path.name)
        atlas.write = write
        atlas.run(argparse.Namespace(prepare=False, minutes=330, gib=meta["remaining_download_gib"]))
        for name in ("decisions.json","results.json","RESULTADOS.md","progress.json"):
            copy_receipt(folder / name, out / name)
        for m in models:
            assert len(list((out / dirs[m].name).glob("*.json"))) >= len(prior[m])
        print("FINAL", (out / "RESULTADOS.md").read_text(encoding="utf8"), flush=True)


if __name__ == "__main__":
    main()
