"""Check standard DDA times against the authors' Table S1 and the local MS1 XIC."""
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from export import HERE, RAW, digest, params, save, values


TABLE_S1 = {
    'DA02': dict(compound='daphnepedunin J', formula='C29H42O8', protonated_mz=519.2948, rt_minutes=10.15),
    'DA05': dict(compound='daphnepedunin I', formula='C31H46O8', protonated_mz=547.3266, rt_minutes=12.70),
    'DA14': dict(compound='stelleralide K', formula='C34H48O11', protonated_mz=633.3262, rt_minutes=7.43),
}


def chromatogram(path, target, rt):
    rows = []
    for _, node in ET.iterparse(path, events=('end',)):
        if node.tag.rsplit('}', 1)[-1] != 'spectrum':
            continue
        cv = params(node)
        if cv['MS:1000511'].get('value') == '1' and 'MS:1000130' in cv:
            observed_rt = float(cv['MS:1000016'].get('value'))
            if abs(observed_rt-rt) <= .3:
                mz, intensity = values(node)
                xic = float(intensity[np.abs(mz-target) <= 10e-6*target].sum())
                rows.append(dict(rt_minutes=observed_rt, xic=xic))
        node.clear()
    if not rows:
        raise ValueError('No MS1 XIC around the expected standard')
    return rows


def main():
    source = RAW / 'mfsa_supplement.pdf'
    out = {}
    for r in json.loads((HERE / 'labels.json').read_bytes()):
        sample = r['source_sample_id']
        table = TABLE_S1[sample]
        assert r['name'].casefold() == table['compound'].casefold() and r['formula'] == table['formula']
        pos = [scan for scan in r['records'] if scan['adduct'] == '[M+H]+']
        assert all(abs(s['rt_minutes']-table['rt_minutes']) <= .12 for s in pos)
        trace = chromatogram(RAW / f'{sample}.mzML', table['protonated_mz'], table['rt_minutes'])
        apex = max(trace, key=lambda p: p['xic'])
        assert apex['xic'] > 0 and abs(apex['rt_minutes']-table['rt_minutes']) <= .08
        out[sample] = dict(table_S1=table, positive_dda=[s['rt_minutes'] for s in pos], apex=apex, xic=trace)
    save(HERE / 'chromatography.json', dict(table_pdf_sha256=digest(source), page=35,
         extraction_window_ppm=10, sample=out))


if __name__ == '__main__':
    main()
