"""One registration module per fully qualified operator."""
from importlib import import_module
from pathlib import Path
from functools import partial


def list_operators(category=None):
    return sorted(f'{p.parent.name}.{p.stem}' for p in Path(__file__).parent.glob('*/*.py')
                  if not p.stem.startswith('_') and category in (None, p.parent.name))


def registration(name):
    if name not in list_operators():
        raise ValueError(f'Unknown operator: {name}')
    return import_module(f'{__name__}.{name}')


def list_implementations(name, backend='cuda'):
    return list(registration(name).implementations(backend))


def get_operator(name, backend='cuda', implementation='default'):
    module = registration(name)
    options = module.implementations(backend)
    if implementation == 'default':
        implementation = module.defaults[backend]
    if implementation not in options:
        raise ValueError(f'Unavailable implementation: {implementation} on {backend}')
    return partial(module.call, backend=backend, implementation=implementation)
