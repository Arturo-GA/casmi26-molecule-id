"""Content-pinned loader for either an intact ZIP or Kaggle's expanded dataset mount."""
def install_payload(source,payload,manifest):
    assert hashlib.sha256((source/'launch_manifest.json').read_bytes()).hexdigest()==PINNED_INPUT_MANIFEST_SHA
    assert manifest['files']['runtime_assets.zip']==PINNED_ARCHIVE_SHA
    payload.mkdir(parents=True,exist_ok=True);checked=0
    for name,digest in manifest['files'].items():
        if name=='runtime_assets.zip':continue
        assert Path(name).name==name and hashlib.sha256((source/name).read_bytes()).hexdigest()==digest,name
        shutil.copyfile(source/name,payload/name);checked+=1
    shutil.copyfile(source/'launch_manifest.json',payload/'launch_manifest.json')
    archive=source/'runtime_assets.zip'
    if archive.is_file():
        assert hashlib.sha256(archive.read_bytes()).hexdigest()==PINNED_ARCHIVE_SHA
        with zipfile.ZipFile(archive) as z:
            assert set(z.namelist())==set(ASSET_HASHES)
            for name in z.namelist():assert not Path(name).is_absolute() and '..' not in Path(name).parts
            z.extractall(payload)
        mode='intact_archive'
    else:
        expanded=source/'runtime_assets';assert expanded.is_dir(),'No archive or expanded runtime_assets directory'
        for name,digest in ASSET_HASHES.items():
            assert not Path(name).is_absolute() and '..' not in Path(name).parts
            src=expanded/name;assert src.is_file() and hashlib.sha256(src.read_bytes()).hexdigest()==digest,name
            dst=payload/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
        mode='kaggle_expanded_archive'
    for name,digest in ASSET_HASHES.items():assert hashlib.sha256((payload/name).read_bytes()).hexdigest()==digest,name
    return dict(status='PASS',mode=mode,flat_files_checked=checked,archive_members_checked=len(ASSET_HASHES),source_manifest_sha256=PINNED_INPUT_MANIFEST_SHA,all_content_hashes_preserved=True)
