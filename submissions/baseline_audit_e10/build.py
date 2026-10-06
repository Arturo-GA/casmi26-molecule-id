import pathlib,json,hashlib
ROOT=pathlib.Path(__file__).resolve().parents[2];HERE=pathlib.Path(__file__).parent
original=(ROOT/'submissions/v29_e9/experiment/kernel.py').read_text(encoding='utf-8')
marker='open("/kaggle/working/e9_evidence.py","w").write('
assert original.count(marker)==1
base=original.split(marker)[0]
compile(base,'control','exec')
for name,slug in [('control','casmi26-v29-control-e10'),('fp_a','casmi26-v29-fp-a-e11')]:
    code=base
    if name=='fp_a':
        a="[_FULL[0] if _FULL else os.path.join(V4MOD, 'fpnet_0.pt')]"
        assert code.count(a)==1
        code=code.replace(a,"[os.path.join(V4MOD, 'fpnet_0.pt')]")
        a="print('engine FP bank:', _FULL[0] if _FULL else 'fpnet_0 (A) FALLBACK', flush=True)"
        assert code.count(a)==1
        code=code.replace(a,"print('engine FP bank: fpnet_0 (A) E11 controlled ablation', flush=True)")
    code+='\njson.dump(dict(experiment='+repr(name)+',status="PASS",queries=len(mols)),open("experiment_validation.json","w"))\n'
    compile(code,name,'exec')
    out=HERE/name;out.mkdir(exist_ok=True)
    (out/'kernel.py').write_text(code,encoding='utf-8')
    meta=json.loads((ROOT/'submissions/v29_e9/experiment/kernel-metadata.json').read_text())
    meta.update(id='jarturo/'+slug,title=slug)
    (out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
    (out/'build.json').write_text(json.dumps(dict(sha256=hashlib.sha256((out/'kernel.py').read_bytes()).hexdigest(),parent_sha256=hashlib.sha256((ROOT/'submissions/v29_e9/experiment/kernel.py').read_bytes()).hexdigest(),change='Remove E9 reranker' if name=='control' else 'E10 plus only main engine fingerprint checkpoint full1 -> A'),indent=2))
    print(name,'compiled',meta['id'])
