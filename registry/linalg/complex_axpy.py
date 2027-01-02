from ...ops.linalg.complex_axpy import complex_axpy as call

defaults = {'cuda': 'cuda_opt08', 'numpy': 'numpy_roll'}
blocks = {'cuda_opt08': (256, 1, ''), 'cuda_b256': (256, 1, '')}


def implementations(backend):
    if backend == 'cuda':
        return {k: f'{v[0]} threads, {v[1]} items per thread' for k, v in blocks.items()}
    if backend == 'numpy':
        return {'numpy_roll': 'vectorized NumPy'}
    raise ValueError('unsupported backend')
