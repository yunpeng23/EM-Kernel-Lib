from ...ops.fdtd import yee_curl_backward_3d as call

defaults = {'cuda': 'cuda_idx07', 'numpy': 'numpy_roll'}
blocks = {'cuda_b256': 256, 'cuda_idx07': 256}


def implementations(backend):
    if backend == 'cuda':
        return {key: ('融合条件版加 int32 保护' if key == 'cuda_idx07' else f'periodic stencil, {size} threads') for key, size in blocks.items()}
    if backend == 'numpy':
        return {'numpy_roll': 'periodic NumPy array shifts'}
    raise ValueError('unknown backend')
