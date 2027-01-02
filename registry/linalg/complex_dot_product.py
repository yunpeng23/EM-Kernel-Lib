from ...ops.linalg.complex_dot_product import complex_dot_product as call

defaults = {'cuda': 'cuda_opt11', 'numpy': 'numpy_roll'}
blocks = {'cuda_opt11': (512, 2, ''), 'cuda_b256': (256, 1, '')}


def implementations(backend):
    if backend == 'cuda':
        return {k: f'{v[0]} threads, {v[1]} items per thread' for k, v in blocks.items()}
    if backend == 'numpy':
        return {'numpy_roll': 'vectorized NumPy'}
    raise ValueError('unsupported backend')
