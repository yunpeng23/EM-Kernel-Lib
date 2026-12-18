from functools import lru_cache
from types import MappingProxyType

from ...ops.fdfd.scalar_transverse_electric_2d import scalar_transverse_electric_2d as call

defaults = {'numpy': 'array_roll', 'cuda': 'cuda_b256'}
blocks = {f'cuda_b{n}': n for n in (64, 128, 256, 512)}


@lru_cache(maxsize=2)
def implementations(backend):
    if backend not in defaults:
        raise ValueError(f'Unknown backend: {backend}')
    items = {'array_roll': 'Periodic array stencil baseline',
             'array_slices': 'Replace roll copies with periodic slices'}
    if backend == 'cuda':
        items.update({key: f'Fused CUDA kernel, block size {n}' for key, n in blocks.items()})
    return MappingProxyType(items)
