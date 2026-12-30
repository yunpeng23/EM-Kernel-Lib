"""Run from this checkout or a trusted experiment copy inside the workspace."""
import importlib.util
from pathlib import Path
import sys


def main():
    source = Path(__file__).resolve().parents[2]
    repo = next((p for p in source.parents if (p / 'tools/bench_operator.py').is_file()
                 and (p / 'frameworks/EM-Kernel-Lib/emkernels.py').is_file()
                 and (source == p / 'frameworks/EM-Kernel-Lib' or p / 'projects' in source.parents)), None)
    if repo is None:
        if (source / 'emkernels.py').is_file():
            sys.path.insert(0, str(source))
        else:
            sys.path.insert(0, str(source.parent))
        from emkernels.benchmark.standalone import run
        return run('fdfd.scalar_transverse_magnetic_2d')
    # Independent oracle is fixed before the first successful development run.
    import hashlib
    oracle = source / 'test/fdfd/test_scalar_transverse_magnetic_2d.py'
    expected = 'e35e84575085a6a016d21321485fb021269418205b109c1b9bfc1e27b42f586f'
    if hashlib.sha256(oracle.read_bytes()).hexdigest() != expected:
        raise RuntimeError('TM oracle differs from the reviewed test module')
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location('emkernels', source / '__init__.py')
    package = importlib.util.module_from_spec(spec)
    sys.modules['emkernels'] = package
    spec.loader.exec_module(package)
    from tools.bench_operator import main as benchmark
    print('emkernels:', source)
    return benchmark('fdfd.scalar_transverse_magnetic_2d')


if __name__ == '__main__':
    raise SystemExit(main())
