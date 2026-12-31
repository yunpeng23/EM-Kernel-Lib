"""Export a self-contained field viewer from the two verified simulation loops."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import basic_chain, yee_loop


def collect(backend):
    """Snapshot only the updated E time level. The DFT includes that same sample."""
    if backend == 'cuda':
        import cupy as cp
        host = cp.asnumpy
    elif backend == 'numpy':
        host = np.copy
    else:
        raise ValueError(backend)
    line, spectrum, volume = [], [], []

    def pulse(e, dft):
        line.append(host(e))
        spectrum.append(host(dft))

    def yee(ez):
        volume.append(host(ez))

    final = basic_chain.run(backend, observe=pulse)
    trace = yee_loop.run(backend, observe=yee)
    line, spectrum, volume = map(np.stack, (line, spectrum, volume))
    np.testing.assert_array_equal(volume[:, 11, 9, 11], trace)
    np.testing.assert_allclose(spectrum[-1, :, 20], final[:2], atol=1e-11, rtol=1e-11)
    expected = np.cumsum(line[:, ::2] * np.exp(-.17j * np.arange(len(line)))[:, None], axis=0)
    np.testing.assert_allclose(spectrum[:, 0] + 1j*spectrum[:, 1], expected, atol=1e-11, rtol=1e-11)
    return dict(line=line, spectrum=spectrum, volume=volume)


def export(path, backend='cuda'):
    fields = collect(backend)
    device = 'NumPy · CPU'
    if backend == 'cuda':
        import cupy as cp
        props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        device = props['name'].decode() + ' · CUDA'
        for key, reference in collect('numpy').items():
            np.testing.assert_allclose(fields[key], reference, atol=1e-11, rtol=1e-11)
    data = {k: v.tolist() for k, v in fields.items()}
    data.update(device=device, verified=backend == 'cuda')
    template = Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    html = template.replace('/*FIELDS*/', payload, 1)
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as output:
        output.write(html)
    print(device, {k: v.shape for k, v in fields.items()}, path.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cuda', 'numpy'], default='cuda')
    parser.add_argument('--output', type=Path, required=True, help='New HTML file outside the checkout')
    args = parser.parse_args()
    export(args.output, args.backend)
