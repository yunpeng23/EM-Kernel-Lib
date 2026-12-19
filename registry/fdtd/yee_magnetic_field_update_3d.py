from types import MappingProxyType
from ...ops.fdtd import yee_magnetic_field_update_3d as call
defaults = {'numpy': 'numpy_roll', 'cuda': 'cuda_b256'}
blocks = {'cuda_b256': 256}
_OPTIONS = {'numpy': MappingProxyType({'numpy_roll': 'periodic forward differences'}), 'cuda': MappingProxyType({'cuda_b256': 'one thread per component'})}
def implementations(backend):
    if backend not in _OPTIONS:
        raise ValueError('Unknown backend')
    return _OPTIONS[backend]
