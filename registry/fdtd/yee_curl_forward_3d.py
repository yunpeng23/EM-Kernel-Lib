from ...ops.fdtd import yee_curl_forward_3d as call

defaults = {'cuda': 'cuda_idx09', 'numpy': 'numpy_roll'}
blocks = {'cuda_b256': 256, 'cuda_idx09': 256}


def implementations(backend):
    if backend == 'cuda':
        return {key: ('融合条件版 64×4' if key == 'cuda_idx09' else f'periodic stencil, {size} threads') for key, size in blocks.items()}
    if backend == 'numpy':
        return {'numpy_roll': 'periodic NumPy array shifts'}
    raise ValueError('unknown backend')
