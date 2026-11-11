"""Derive runtime copies without modifying prior experiment code or weights."""
from common import *
manifest={}
p=ROOT/'experiments/r18_rare_elements_blind30/infer.py';src=p.read_text()
src=src.replace("WORK=HERE/'work';INPUT=WORK/'r10_features'","WORK=HERE/sys.argv[1];INPUT=WORK/'r10_features'")
src=src.replace("torch.cuda.set_per_process_memory_fraction(.375)","torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory))")
src=src.replace("(HERE/'inference_audit.json')","(WORK/'inference_audit.json')")
assert "WORK=HERE/sys.argv[1]" in src and "(WORK/'inference_audit.json')" in src
dst=HERE/'infer.py';assert not dst.exists();dst.write_text(src,encoding='utf-8');manifest['infer.py']=dict(source=str(p.relative_to(ROOT)),source_sha256=sha(p),sha256=sha(dst),changes=['arm work directory via argv1','GPU allocator at most6GiB','audit per arm'])
p=ROOT/'experiments/r10_r8_confirmation_0479_gpu/upload/physical_gpu.py';src=p.read_text()
src=src.replace('import hashlib,json,time,sys','import hashlib,json,time,sys,ctypes\nctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p\nctypes.windll.kernel32.SetProcessAffinityMask.argtypes=[ctypes.c_void_p,ctypes.c_size_t]\nassert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(),1)')
src=src.replace('torch.cuda.set_per_process_memory_fraction(.6)','torch.cuda.set_per_process_memory_fraction(min(1.,6*1024**3/torch.cuda.get_device_properties(0).total_memory))')
src=src.replace("if (UP/'r8_manifest.json').exists():","if (UP/'r8_manifest.json').exists() or (UP/'physical.npz').exists():")
dst=HERE/'physical_gpu.py';assert not dst.exists();dst.write_text(src,encoding='utf-8');manifest['physical_gpu.py']=dict(source=str(p.relative_to(ROOT)),source_sha256=sha(p),sha256=sha(dst),changes=['one-core affinity','GPU allocator at most6GiB','refuse physical overwrite'])
save(HERE/'runtime_derivation.json',manifest);print('Two derived frozen runtimes ready; old code unchanged')
