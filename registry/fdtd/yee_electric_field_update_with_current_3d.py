from ...ops.fdtd import yee_electric_field_update_with_current_3d as call

defaults = {'cuda': 'cuda_idx03', 'numpy': 'numpy_roll'}
blocks = {'cuda_b256': 256, 'cuda_idx03': 256}


def implementations(backend):
    if backend == 'cuda':
        return {key: ('32x4 grid, 256-thread fallback' if key == 'cuda_idx03' else f'periodic stencil, {size} threads') for key, size in blocks.items()}
    if backend == 'numpy':
        return {'numpy_roll': 'periodic NumPy array shifts'}
    raise ValueError('unknown backend')
