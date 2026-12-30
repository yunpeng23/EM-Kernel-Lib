from ...ops.fem.fem_tetrahedral_element_matrix import fem_tetrahedral_element_matrix as call

defaults = {'cuda': 'cuda_idx13', 'numpy': 'numpy_roll'}
blocks = {'cuda_b256': (256, 1, ''), 'cuda_idx13': (256, 1, '')}


def implementations(backend):
    if backend == 'cuda':
        return {k: f'{v[0]} threads, {v[1]} items per thread' for k, v in blocks.items()}
    if backend == 'numpy':
        return {'numpy_roll': 'vectorized NumPy'}
    raise ValueError('unsupported backend')
