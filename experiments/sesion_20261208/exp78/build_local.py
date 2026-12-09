"""Compile the two shipped Cython fragment enumerators as workspace-local Windows extensions."""

import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import numpy as np

HERE = Path(__file__).resolve().parent
SITE = HERE/'site'
SOURCE = HERE/'upstream/fragnnet/src/fragnnet'
BUILD = HERE/'build'


def main():
    BUILD.mkdir(exist_ok=True)
    env = {**os.environ, 'PYTHONPATH': str(SITE), 'ZIG_GLOBAL_CACHE_DIR': str(BUILD/'zig-cache'),
           'ZIG_LOCAL_CACHE_DIR': str(BUILD/'zig-local-cache')}
    zig = SITE/'ziglang/zig.exe'
    python_lib = Path(sys.base_prefix)/'libs'/f'python{sys.version_info.major}{sys.version_info.minor}.lib'
    for part, name in (('frag','compute_frags'),('frag','multi_cut_bfs'),('massformer','algos')):
        folder=SOURCE/part
        original = folder/f'{name}.pyx'
        dest = BUILD/f'{name}.c'
        extension = folder/(name+sysconfig.get_config_var('EXT_SUFFIX'))
        if extension.is_file() and extension.stat().st_mtime>=original.stat().st_mtime:
            continue
        subprocess.run([sys.executable,'-m','cython','-3','-o',str(dest),str(original)],env=env,check=True,cwd=BUILD)
        subprocess.run([str(zig),'cc','-target','x86_64-windows-gnu','-O2','-shared',
                        '-Wno-cpp','-I'+sysconfig.get_path('include'),'-I'+np.get_include(),
                        str(dest),str(python_lib),'-o',str(extension)],env=env,check=True,cwd=BUILD)
        print(extension, extension.stat().st_size, flush=True)


if __name__=='__main__':
    main()
