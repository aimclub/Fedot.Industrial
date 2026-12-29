"""Build the optional quantile CPU backend in a source checkout, never at import time."""
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory

from setuptools import Distribution, Extension
from setuptools.command.build_ext import build_ext


def main():
    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64'):
        raise SystemExit('This backend requires 64-bit Windows on x86-64 and MSVC.')
    if any(os.getenv(key) for key in ('CL', '_CL_', 'LINK', '_LINK_')):
        raise SystemExit('Unset compiler and linker overrides before building the numerical backend.')
    source = Path(__file__).resolve().with_name('quantile_avx2.cpp')
    target = source.parents[1] / 'fedot_ind/core/operation/transformation/torch_backend/statistical'
    extension = Extension('_quantile_avx2', [str(source)], language='c++',
                          extra_compile_args=['/std:c++17', '/O2', '/fp:strict', '/arch:AVX2', '/EHsc'])
    command = build_ext(Distribution({'name': 'industrial_quantile_local', 'ext_modules': [extension]}))
    with TemporaryDirectory(dir=target) as tmp:
        command.ensure_finalized()
        command.compiler = 'msvc'
        command.build_lib = command.build_temp = tmp
        command.force = True
        command.run()
        binary = Path(command.get_ext_fullpath(extension.name))
        binary.replace(target / binary.name)
        print(target / binary.name)


if __name__ == '__main__':
    main()
