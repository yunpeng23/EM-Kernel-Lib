"""Normalized 1D transverse pulse in a 3D array plus independent frequency and FEM checks."""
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


def advance(backend, gain=1., position=32, absorption=1.):
    """Advance one step per next/send; send a scalar for an additional soft source."""
    xp = array_module(backend)

    def op(name):
        return get_operator('fdtd.' + name + '_3d', backend)

    cpml = op('fdtd_cpml_update')
    inject = op('fdtd_source_injection')
    probe = op('fdtd_probe_sampling')
    dft = op('fdtd_dft_accumulation')
    grad = op('yee_gradient')
    spacing = (1., 1., 1.)
    dt, phase = .5, .17
    e = xp.zeros((2, 3, 65))
    h, psi_e, psi_h, source = (xp.zeros_like(e) for _ in range(4))
    source[..., position] = 1
    ones = xp.ones_like(e)
    # Precomputed exponential memory coefficients for kappa=1, alpha=0.
    def profile(offset):
        distance = xp.abs(xp.arange(65) + offset - 32)
        loss = absorption * xp.maximum((distance - 24) / 8, 0)**3
        b = ones * xp.exp(-dt * loss)
        return b - 1, b, ones

    edge, face = profile(0.), profile(.5)
    spectrum = xp.zeros((2, *probe(e).shape))
    step, impulse = 0, 0.
    while True:
        g = grad(e, spacing)[2]
        psi_h, gh = cpml(g, psi_h, *face)
        hn = h - dt * gh
        psi_e, ge = cpml(hn - xp.roll(hn, 1, axis=2), psi_e, *edge)
        en = inject(e - dt * ge, source, gain * np.exp(-((step-8)/3)**2) + impulse)
        receivers = probe(en)
        spectrum = dft(spectrum, receivers, phase * step)
        impulse = yield en, spectrum, e, (hn + h) / 2, receivers
        impulse = 0. if impulse is None else impulse
        h, e = hn, en
        step += 1


def run(backend, *, observe=None):
    xp = array_module(backend)

    flux = get_operator('fdtd.yee_poynting_vector_3d', backend)
    energy = get_operator('fdtd.yee_energy_density_3d', backend)
    charge = get_operator('fdtd.yee_electric_flux_divergence_3d', backend)
    spacing, phase = (1., 1., 1.), .17
    simulation = advance(backend)
    samples = []
    for _ in range(96):
        e, spectrum, previous, h_mid, receivers = next(simulation)
        samples.append(receivers[0, 0, 20])
        if observe is not None:
            observe(e[0, 0], spectrum[:, 0, 0])

    material = xp.ones((3, *e.shape))
    zero = xp.zeros_like(e)
    ones = xp.ones_like(e)
    electric = xp.stack([previous, zero, zero])
    magnetic = xp.stack([zero, h_mid, zero])
    xp.testing.assert_allclose(charge(electric, material, spacing), 0., atol=1e-12)
    density = energy(electric, magnetic, material, material)
    power = flux(electric, magnetic)
    trace = xp.stack(samples)
    z = xp.sum(trace * xp.exp(-1j * phase * xp.arange(len(samples))))
    xp.testing.assert_allclose(spectrum[:, 0, 0, 20], xp.stack([z.real, z.imag]), atol=1e-11)
    assert float(xp.max(xp.abs(trace))) > .01 and float(density.min()) >= 0

    helm = get_operator('fdfd.fdfd_helmholtz_3d', backend)
    mode = xp.exp(2j * np.pi * xp.arange(65) / 65) * ones
    u = xp.stack([mode.real, mode.imag])
    xp.testing.assert_allclose(helm(u, ones, zero, spacing, 1., 1.),
                               (4*np.sin(np.pi/65)**2 - 1)*u, atol=1e-12)
    element = get_operator('fem.fem_tetrahedral_element_matrix', backend)
    gradients = xp.vstack([-xp.ones(3), xp.eye(3)])[:, :, None]
    matrix = element(gradients, xp.array([1./6]), xp.ones(1))[:, :, 0]
    xp.testing.assert_allclose(matrix.sum(axis=0), 0., atol=1e-12)
    xp.testing.assert_allclose(matrix, matrix.T)
    return np.array([float(z.real), float(z.imag), float(density.sum()), float(power[2].sum())])


if __name__ == '__main__':
    host, device = run('numpy'), run('cuda')
    np.testing.assert_allclose(host, device, atol=1e-11, rtol=1e-11)
    print('DFT real/imag, energy, z flux:', device)
