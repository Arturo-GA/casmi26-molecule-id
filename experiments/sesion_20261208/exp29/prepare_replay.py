"""Prepare a private, unlaunched .531 replay from the frozen MFSA panel."""

import json
from pathlib import Path
from shutil import copyfile
import sys

from extract import HERE, ROOT, digest, read, write

sys.path.insert(0,str(ROOT/'baseline'))
import build_private_replay as builder

DATASET='jarturo/casmi26-mfsa-exp29-blind'
KERNEL='jarturo/casmi26-mfsa-exp29-base0531'


def prepare():
    panel=HERE/'blind/casmi_blind_panel.parquet'
    blind=read(panel.with_name('blind_manifest.json'))
    census=read(HERE/'cohort_manifest.json')
    if blind!=census['blind'] or blind['sha256']!=digest(panel) or blind['molecules']<1:
        raise ValueError('Only the sealed anonymous MFSA panel can be staged')
    output=HERE/'replay'
    kernel=output/'kernel'
    upload=output/'upload'
    upload.mkdir(parents=True,exist_ok=True)
    for file in (panel,panel.with_name('blind_manifest.json')):
        copyfile(file,upload/file.name)
    write(upload/'dataset-metadata.json',dict(id=DATASET,title='CASMI26 MFSA Exp29 blind validation',
          licenses=[{'name':'CC-BY-4.0'}],description='Experimental isolated standards from Zhang et al. MFSA, '
          'https://doi.org/10.1126/sciadv.adw4693 and https://doi.org/10.5281/zenodo.15503081. '
          'Filtered DDA and anonymized MS/MS normalized to base peak. Private validation.'))
    # The comparator guards actual panel identity/count; the generic minimum exists only for the original panel.
    n=blind['molecules']
    builder.BOOTSTRAP=builder.BOOTSTRAP.replace('len(_query_ids) >= 30',f'len(_query_ids) == {n}')
    builder.POSTFLIGHT=builder.POSTFLIGHT.replace('len(_r_ids) >= 30',f'len(_r_ids) == {n}')
    builder.build(kernel,DATASET,KERNEL)
    meta=read(kernel/'kernel-metadata.json')
    assert meta['is_private'] and not meta['enable_internet']
    assert {r.name for r in upload.iterdir()}=={'casmi_blind_panel.parquet','blind_manifest.json','dataset-metadata.json'}
    write(output/'preflight.json',dict(dataset=DATASET,kernel=KERNEL,panel=blind,private=True,
          competition_submission=False,kaggle_push_performed=False,collaboration_required_before_push=True,
          files={f.relative_to(output).as_posix():digest(f) for folder in (kernel,upload) for f in folder.iterdir()}))


if __name__=='__main__':
    prepare()
