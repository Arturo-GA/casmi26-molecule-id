"""Download the public decoder and its tokenizer from pinned author-authorized mirrors."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha1
from pathlib import Path

import requests

ASSETS = Path(__file__).resolve().parent / "assets"
REPOS = {
    "MLM": ("a139951c6cd2b6f31be9a53623a869610ee1d7ec", "mlm",
            ["ms_gpt_mlm.pt", "mlm_pretraining.yaml", "README.md"]),
    "SAFE-GPT-Base": ("8d0560e93964a3344e724153c1bc83178d4a9d8f", "safe_gpt_base",
                      ["config.json", "tokenizer.json", "generation_config.json", "README.md"]),
}


def verified(path, meta):
    if not path.exists() or path.stat().st_size != meta["size"]:
        return False
    if "lfs" in meta:
        with path.open("rb") as handle:
            return file_digest(handle, "sha256").hexdigest() == meta["lfs"]["sha256"]
    return sha1(f"blob {meta['size']}\0".encode() + path.read_bytes()).hexdigest() == meta["blobId"]


def fetch(task):
    url, path, meta = task
    path.parent.mkdir(parents=True, exist_ok=True)
    if not verified(path, meta):
        partial = path.with_suffix(path.suffix + ".part")
        with requests.get(url, stream=True, timeout=(20, 180)) as resp:
            resp.raise_for_status()
            with partial.open("wb") as out:
                for block in resp.iter_content(2**20):
                    out.write(block)
        if not verified(partial, meta):
            raise ValueError(f"Invalid size or hash for {path.name}")
        partial.replace(path)
    print(path.relative_to(ASSETS), path.stat().st_size, flush=True)


def main():
    tasks = []
    for suffix, (revision, directory, names) in REPOS.items():
        repo = f"nielsr/MS-GPT-{suffix}"
        response = requests.get(f"https://huggingface.co/api/models/{repo}/revision/{revision}",
                                params={"blobs": "true"}, timeout=30)
        response.raise_for_status()
        data = response.json()
        assert data["sha"] == revision
        entries = {f["rfilename"]: f for f in data["siblings"]}
        for name in names:
            tasks.append((f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
                          ASSETS / directory / name, entries[name]))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, tasks))


if __name__ == "__main__":
    main()
