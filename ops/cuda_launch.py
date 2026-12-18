from pathlib import Path
import numpy as np

categories = {'csr_spmv': 'linalg', 'yee_e': 'fdtd'}


def raw_candidate(cp, operator, block):
    kernels = {}

    def run(a, p):
        primary = a[{'csr_spmv': 'data', 'yee_e': 'e'}[operator]]
        precision = 'float' if primary.dtype in (np.dtype('float32'), np.dtype('complex64')) else 'double'
        key = (operator, precision)
        if key not in kernels:
            source = (Path(__file__).resolve().parents[1] / 'src' / categories[operator] / (operator + '.cu')).read_text(encoding='utf-8')
            source = source.replace('REAL_TYPE', precision)
            kernels[key] = cp.RawKernel(source, operator, options=('--std=c++17',))
        scalar = np.float32 if precision == 'float' else np.float64
        if operator == 'csr_spmv':
            n = len(a['indptr']) - 1
            out = cp.empty(n, dtype=primary.dtype)
            args = (a['data'], a['indices'], a['indptr'], a['x'], out, np.int64(n))
        else:
            nx, ny, nz = a['e'].shape[1:]
            n = 3 * nx * ny * nz
            out = cp.empty_like(primary)
            args = (a['e'], a['h'], a['sigma'], a['epsilon'], out,
                    np.int64(nx), np.int64(ny), np.int64(nz),
                    *(scalar(s) for s in p['spacing']), scalar(p['dt']))
        if n:
            kernels[key](((n + block - 1) // block,), (block,), args)
        return out
    return run
