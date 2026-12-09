"""Check the private dataset listing without changing it."""

import argparse
import hashlib
import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import ApiGetDatasetRequest, KaggleApi


def verify(dataset, local_dir):
    api = KaggleApi()
    api.authenticate()
    owner, slug = dataset.split("/", 1)
    request = ApiGetDatasetRequest()
    request.owner_slug = owner
    request.dataset_slug = slug
    with api.build_kaggle_client() as client:
        remote = client.datasets.dataset_api_client.get_dataset(request)
        private = remote.is_private
        version = remote.current_version_number
    if private is not True:
        raise ValueError("The dataset must be private")
    status = api.dataset_status(dataset)
    if status != "ready":
        print(json.dumps(dict(dataset=dataset, private=private, version=version, status=status)))
        return None
    listing = api.dataset_list_files(dataset)
    if listing.error_message or listing.next_page_token:
        raise ValueError(listing.error_message or "Unexpected extra dataset inventory page")
    remote_files = {item.name: item.total_bytes for item in listing.files}
    locals_ = {path.name: path for path in local_dir.iterdir()
               if path.is_file() and path.name != "dataset-metadata.json"}
    if remote_files != {name: path.stat().st_size for name, path in locals_.items()}:
        raise ValueError(f"The remote names or sizes differ from the local package: {remote_files}")
    local_manifest = {}
    for name, path in locals_.items():
        with path.open("rb") as handle:
            local_manifest[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return dict(dataset=dataset, private=private, version=version, status=status,
                uploaded_files=remote_files, total_bytes=sum(remote_files.values()),
                local_sha256=local_manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.dataset, args.local)
    if result is None:
        raise SystemExit(2)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
