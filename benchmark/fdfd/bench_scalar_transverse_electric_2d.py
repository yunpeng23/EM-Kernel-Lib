"""Run from this checkout or a trusted experiment copy inside the workspace."""
import importlib.util
from pathlib import Path
import sys


def main():
    source = Path(__file__).resolve().parents[2]
    repo = next(p for p in source.parents if (p / 'tools/bench_operator.py').is_file())
    trusted = repo / 'frameworks' / 'EM-Kernel-Lib' / 'test' / 'fdfd' / 'test_scalar_transverse_electric_2d.py'
    local = source / 'test' / 'fdfd' / trusted.name
    if local.read_bytes() != trusted.read_bytes():
        raise RuntimeError('Experiment reference differs from the trusted CPU reference')
    for relative in ('test/validation.py', 'workloads.py'):
        if (source / relative).read_bytes() != (trusted.parents[2] / relative).read_bytes():
            raise RuntimeError(f'Experiment differs from trusted {relative}')
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location('emkernels', source / '__init__.py')
    package = importlib.util.module_from_spec(spec)
    sys.modules['emkernels'] = package
    spec.loader.exec_module(package)
    from tools.bench_operator import main as benchmark
    print('emkernels:', source)
    return benchmark('fdfd.scalar_transverse_electric_2d')


if __name__ == '__main__':
    raise SystemExit(main())
