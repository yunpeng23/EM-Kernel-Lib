"""Periodic Yee loop in normalized units. Run from the library root with python -m examples.yee_loop."""
import numpy as np

from emkernels.registry import get_operator


def array_module(backend):
    if backend == 'cuda':
        import cupy as xp
    elif backend == 'numpy':
        xp = np
    else:
        raise ValueError(backend)

    return xp


def advance(backend, gain=1., dielectric=2.):
    """Yield updated Ez, with the same per-step physics checks as the batch example."""
    xp = array_module(backend)

    def op(name):
        return get_operator('fdtd.yee_' + name + '_3d', backend)

    magnetic, electric = op('magnetic_field_update'), op('electric_field_update_with_current')
    forward, backward = op('curl_forward'), op('curl_backward')
    divergence = op('magnetic_flux_divergence')
    spacing, dt = (1., .9, 1.1), .3
    e = xp.zeros((3, 17, 19, 23), dtype=xp.float64)
    h, j = xp.zeros_like(e), xp.zeros_like(e)
    mu, eps = xp.ones_like(e), xp.ones_like(e)
    eps[:, 10:] = dielectric
    sigma = xp.full_like(e, .02)
    step, impulse = 0, 0.
    while True:
        j[2, 8, 9, 11] = gain * np.exp(-((step - 6) / 2.5)**2) + impulse
        hn = magnetic(e, h, mu, spacing, dt)
        en = electric(e, hn, eps, sigma, j, spacing, dt)
        # Cross-check fused updates against independently registered curls.
        xp.testing.assert_allclose(hn, h - dt * forward(e, spacing) / mu, atol=1e-12, rtol=1e-12)
        rhs = (eps - dt * sigma / 2) * e + dt * (backward(hn, spacing) - j)
        xp.testing.assert_allclose(en, rhs / (eps + dt * sigma / 2), atol=1e-12, rtol=1e-12)
        xp.testing.assert_allclose(divergence(hn, mu, spacing), 0., atol=1e-12)
        h, e = hn, en
        impulse = yield e[2]
        impulse = 0. if impulse is None else impulse
        step += 1


def run(backend, steps=32, *, observe=None):
    xp = array_module(backend)

    simulation = advance(backend)
    trace = xp.empty(steps)
    for step in range(steps):
        ez = next(simulation)
        trace[step] = ez[11, 9, 11]
        if observe is not None:
            observe(ez)
    return trace.get() if backend == 'cuda' else trace


if __name__ == '__main__':
    cpu, gpu = run('numpy'), run('cuda')
    np.testing.assert_allclose(cpu, gpu, atol=1e-12, rtol=1e-12)
    assert np.max(np.abs(cpu)) > 1e-6
    print('Ez probe:', gpu)
