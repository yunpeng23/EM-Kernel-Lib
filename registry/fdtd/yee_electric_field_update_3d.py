from types import MappingProxyType

from ...ops.fdtd import yee_electric_field_update_3d as call

defaults = {'numpy': 'numpy_roll', 'cuda': 'cuda_opt20'}
blocks = {'cuda_b256': 256, 'cuda_opt20': 128}
_OPTIONS = {
    'numpy': MappingProxyType({'numpy_roll': 'Periodic finite differences with NumPy'}),
    'cuda': MappingProxyType({'cuda_opt20': '显式坐标融合，128 线程块', 'cuda_b256': 'One thread per electric edge, 256 threads per block'}),
}


def implementations(backend):
    if backend not in _OPTIONS:
        raise ValueError('Unknown backend')
    return _OPTIONS[backend]
