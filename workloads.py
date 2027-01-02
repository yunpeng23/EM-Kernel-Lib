"""Deterministic workloads, strict task configuration and small held-out cases."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np
from emkernels.registry.candidates import OPERATORS, TE, YEE, MAG, DIV, CUR, TM, CURL_F, CURL_B, canonical


@dataclass
class Case:
    name: str
    arrays: dict
    params: dict


def positive(value, name, integer=False, maximum=None):
    valid = type(value) is int if integer else type(value) in (int, float)
    if not valid or not math.isfinite(value) or value <= 0 or (maximum is not None and value > maximum):
        raise ValueError('invalid ' + name)
    return value


def load_task(path):
    path = Path(path)
    if not path.exists() and path.parent.name == 'te2d' and path.parent.parent.name == 'projects':
        path = path.parent.parent / 'fdfd' / TE.split('.')[1] / path.name
    spec = json.loads(path.read_text(encoding='utf-8'))
    validate_task(spec)
    return spec


# Default development workloads live beside the operator-specific input generators.
DEFAULT_CASES = {
    TE: ((512, 512), (2048, 2048), (4096, 4096)),
    YEE: ((64, 64, 64), (128, 128, 128), (256, 256, 256)),
    MAG: ((64,64,64), (128,128,128), (256,256,256)),
}
DTYPES = {TE: ('complex64', 'complex128'), YEE: ('float32', 'float64'), MAG: ('float32', 'float64')}


DEFAULT_CASES[DIV] = DEFAULT_CASES[MAG]
DTYPES[DIV] = DTYPES[MAG]
DEFAULT_CASES[CUR] = DEFAULT_CASES[MAG]
DTYPES[CUR] = DTYPES[MAG]
DEFAULT_CASES[TM] = DEFAULT_CASES[TE]
DTYPES[TM] = DTYPES[TE]


DEFAULT_CASES[CURL_F] = DEFAULT_CASES[MAG]
DTYPES[CURL_F] = DTYPES[MAG]
DEFAULT_CASES[CURL_B] = DEFAULT_CASES[MAG]
DTYPES[CURL_B] = DTYPES[MAG]


BASIC = {
    'fdtd.yee_field_interpolation_3d': ({'field': (3,)}, 3, {'spacing': [0.7, 1.1, 0.9], 'origin': [0.0, 0.0, 0.0], 'kind': 'E'}),
    'fdtd.yee_point_sampling_3d': ({'field': (3,)}, 3, {}),
    'fdtd.multifrequency_dft_3d': ({'acc': (2, 4), 'sample': ()}, 3, {}),
    'fdtd.plane_wave_tfsf_3d': ({'e': (3,), 'h': (3,), 'epsilon': (3,), 'sigma': (3,), 'mu': (3,)}, 3, {'spacing': [0.7, 1.1, 0.9], 'dt': 0.04}),
    'fdtd.yee_nonuniform_curl_3d': ({'field': (3,)}, 3, {}),
    'fdtd.yee_fused_step_3d': ({'e': (3,), 'h': (3,), 'epsilon': (3,), 'sigma': (3,), 'mu': (3,)}, 3, {'spacing': [0.7, 1.1, 0.9], 'dt': 0.04}),
    'fdtd.magnetic_dipole_source_3d': ({'h': (3,), 'm': (3,), 'mu': (3,)}, 3, {'dt': 0.04}),
    'fdtd.electric_dipole_source_3d': ({'e': (3,), 'j': (3,), 'epsilon': (3,)}, 3, {'dt': 0.04}),
    'fdtd.yee_material_interpolation_3d': ({'material': ()}, 3, {}),
    'fdtd.yee_material_coefficient_3d': ({'epsilon': (3,), 'sigma': (3,)}, 3, {'dt': 0.04}),
    'fdtd.yee_cpml_magnetic_update_3d': ({'h': (3,), 'e': (3,), 'psi_h': (6,), 'mu': (3,), 'a_h': (6,), 'b_h': (6,), 'kappa_h': (6,)}, 3, {'spacing': [0.7, 1.1, 0.9], 'dt': 0.04}),
    'fdtd.yee_cpml_electric_update_3d': ({'e': (3,), 'h': (3,), 'psi_e': (6,), 'epsilon': (3,), 'sigma': (3,), 'a_e': (6,), 'b_e': (6,), 'kappa_e': (6,)}, 3, {'spacing': [0.7, 1.1, 0.9], 'dt': 0.04}),
    'fdtd.yee_pmc_boundary_3d': ({'field': (3,)}, 3, {'faces': 63}),
    'fdtd.yee_pec_boundary_3d': ({'field': (3,)}, 3, {'faces': 63}),
    'fdtd.yee_electric_flux_divergence_3d': ({'e': (3,), 'epsilon': (3,)}, 3, {'spacing': [0.7, 1.1, 0.9]}),
    'fdtd.yee_gradient_3d': ({'phi': ()}, 3, {'spacing': [0.7, 1.1, 0.9]}),
    'fdtd.yee_poynting_vector_3d': ({'e': (3,), 'h': (3,)}, 3, {}),
    'fdtd.yee_energy_density_3d': ({'e': (3,), 'h': (3,), 'epsilon': (3,), 'mu': (3,)}, 3, {}),
    'fdtd.fdtd_cpml_update_3d': ({'g': (), 'psi': (), 'a': (), 'b': (), 'kappa': ()}, 3, {}),
    'fdtd.fdtd_source_injection_3d': ({'field': (), 'source': ()}, 3, {'scale': 0.4}),
    'fdtd.fdtd_probe_sampling_3d': ({'field': ()}, 3, {}),
    'fdtd.fdtd_dft_accumulation_3d': ({'acc': (2,), 'sample': ()}, 3, {'phase': 0.7}),
    'fdfd.fdfd_helmholtz_3d': ({'u': (2,), 'epsilon': (), 'sigma': ()}, 3, {'spacing': [0.7, 1.1, 0.9], 'omega': 0.8, 'mu': 1.2}),
    'fem.fem_tetrahedral_element_matrix': ({'grad': (4, 3), 'volume': (), 'coefficient': ()}, 1, {}),
}
for _op, (_, _rank, _) in BASIC.items():
    DEFAULT_CASES[_op] = [(4096,), (32768,), (262144,)] if _rank == 1 else [(n, n, n) for n in (32, 64, 128)]
    DTYPES[_op] = ('float32', 'float64')


CASE_MODULES = {}


def development_task(operator, backend, overrides=None):
    operator = canonical(operator)
    data = dict(overrides or {})
    if canonical(data.get('operator', operator)) != operator:
        raise ValueError('benchmark task belongs to a different operator')
    data.update(operator=operator, backend=backend)
    data.setdefault('name', operator.split('.')[-1])
    data.setdefault('seed', 20261219 if operator in (YEE, MAG, DIV, CUR, CURL_F, CURL_B) else 20261216)
    data.setdefault('dtype', DTYPES.get(operator, ('complex64',))[0])
    if 'cases' not in data:
        if operator not in DEFAULT_CASES:
            raise ValueError('specify cases for this operator')
        data['cases'] = [list(shape) for shape in DEFAULT_CASES[operator]]
    data.setdefault('measurement', dict(warmup=5, repeats=9, batch=10))
    data.setdefault('budget', dict(max_seconds=600))
    # Old workload files can supply inputs without enabling search.
    data.pop('acceptance', None)
    data.pop('candidates', None)
    data['budget'] = dict(data['budget'])
    data['budget'].pop('max_candidates', None)
    validate_task(data, development=True)
    return data


def validate_task(s, *, development=False):
    if not isinstance(s, dict):
        raise ValueError("task must be an object")
    if "operator" in s:
        s = dict(s, operator=canonical(s["operator"]))
    required = {'name', 'operator', 'backend', 'dtype', 'cases', 'seed', 'budget', 'measurement'}
    if not development:
        required.add('acceptance')
    if set(s) - required - {'parameters', 'candidates', 'device', 'baseline'} or required - set(s):
        raise ValueError('unknown or missing task fields')
    import re
    if not isinstance(s['name'], str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}', s['name']):
        raise ValueError('unsafe task name')
    if s['operator'] not in OPERATORS or s['backend'] not in ('numpy', 'cuda'):
        raise ValueError('unknown operator or backend')
    expected = DTYPES[s['operator']]
    if s['dtype'] not in expected:
        raise ValueError('dtype not supported for operator')
    if type(s['seed']) is not int or not 0 <= s['seed'] < 2**32:
        raise ValueError('seed must be a nonnegative 32-bit integer')
    if type(s.get('device', 0)) is not int or s.get('device', 0) < 0:
        raise ValueError('invalid logical CUDA device')
    if not isinstance(s['cases'], list) or not 1 <= len(s['cases']) <= 8:
        raise ValueError('one to eight cases required')
    for shape in s['cases']:
        if not isinstance(shape, list) or len(shape) != len(DEFAULT_CASES[s['operator']][0]):
            raise ValueError('case dimensions invalid')
        for size in shape:
            positive(size, 'case dimension', True, 4194304 if s['operator'].startswith('linalg.') else 1000000)
        if math.prod(shape) > (256**3 if s['operator'] == MAG else 4096**2):
            raise ValueError('case exceeds built-in workload size limit')
    if set(s['budget']) != ({'max_seconds'} if development else {'max_candidates', 'max_seconds'}):
        raise ValueError('budget fields invalid')
    if not development:
        positive(s['budget']['max_candidates'], 'max_candidates', True, 32)
    positive(s['budget']['max_seconds'], 'max_seconds', maximum=86400)
    if set(s['measurement']) != {'warmup', 'repeats', 'batch'}:
        raise ValueError('measurement fields invalid')
    for key, maximum in [('warmup', 100), ('repeats', 101), ('batch', 1000)]:
        positive(s['measurement'][key], key, True, maximum)
    if s['measurement']['repeats'] < 5:
        raise ValueError('at least five repetitions required')
    if 'baseline' in s and (development or not isinstance(s['baseline'], str) or not s['baseline']):
        raise ValueError('invalid baseline ID')
    if not development:
        if set(s['acceptance']) != {'min_speedup', 'max_regression'}:
            raise ValueError('acceptance fields invalid')
        positive(s['acceptance']['min_speedup'], 'min_speedup')
        if s['acceptance']['min_speedup'] <= 1:
            raise ValueError('min_speedup must exceed one')
        regression = s['acceptance']['max_regression']
        if type(regression) not in (int, float) or not math.isfinite(regression) or not 0 <= regression < 1:
            raise ValueError('max_regression must lie in [0, 1)')
        if 'candidates' in s and (not isinstance(s['candidates'], list) or not s['candidates'] or
                                  any(not isinstance(x, str) for x in s['candidates']) or
                                  len(set(s['candidates'])) != len(s['candidates'])):
            raise ValueError('candidate IDs must be a nonempty list of unique strings')
    defaults = parameters(s['operator'])
    custom = s.get('parameters', {})
    if not isinstance(custom, dict) or set(custom) - set(defaults):
        raise ValueError('unknown physical parameter')
    defaults.update(custom)
    if s['operator'] in BASIC:
        for key, value in defaults.items():
            if key == 'spacing':
                if not isinstance(value, (list, tuple)) or len(value) != 3:
                    raise ValueError('three steps required')
                for step in value:
                    positive(step, key)
            elif key == 'kind':
                if value not in ('E', 'H'):
                    raise ValueError('invalid Yee field kind')
            elif key == 'origin':
                if not isinstance(value, (tuple, list)) or len(value) != 3 or not all(math.isfinite(v) for v in value):
                    raise ValueError('invalid grid origin')
            elif key == 'faces':
                if type(value) is not int or not 0 <= value <= 63:
                    raise ValueError('invalid face mask')
            elif key in ('omega', 'mu', 'dt'):
                positive(value, key)
            elif type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError('finite scalar required')
        return
    if not isinstance(defaults['spacing'], (list, tuple)) or len(defaults['spacing']) != len(DEFAULT_CASES[s['operator']][0]):
        raise ValueError('invalid spacing')
    for step in defaults.get('spacing', []):
        positive(step, 'spacing')
    if s['operator'] in (DIV, CURL_F, CURL_B):
        return
    if s['operator'] in (YEE, MAG, DIV, CUR, CURL_F, CURL_B):
        positive(defaults['dt'], 'dt')
        return
    if s['operator'] == TM:
        positive(defaults['omega'], 'omega')
    positive(defaults['mu'], 'mu')
    if 'omega' in defaults and (type(defaults['omega']) not in (int, float) or
                                not math.isfinite(defaults['omega']) or defaults['omega'] < 0):
        raise ValueError('omega must be finite and nonnegative')


def parameters(operator):
    operator = canonical(operator)
    if operator in BASIC:
        return dict(BASIC[operator][2])
    if operator in (DIV, CURL_F, CURL_B):
        return dict(spacing=[0.7, 1.1, 0.9])
    if operator in (YEE, MAG, DIV, CUR, CURL_F, CURL_B):
        return dict(spacing=[0.7, 1.1, 0.9], dt=0.04)
    if operator not in (TE, TM):
        raise ValueError('unknown operator: ' + operator)
    return dict(spacing=[0.7, 1.3], omega=0.8, mu=1.2)


def _basic_case(operator, shape, dtype, seed, p, rng):
    fields, rank, _ = BASIC[operator]
    if len(shape) != rank or dtype.name not in DTYPES[operator]:
        raise ValueError('wrong rank or dtype')
    arrays = {}
    bounds = {'a': (-.2, 0), 'b': (.1, 1), 'sigma': (0, .5)}
    for name, prefix in fields.items():
        default = (1, 2) if name in ('epsilon', 'mu', 'volume', 'coefficient', 'kappa') else (-1, 1)
        key = name.split('_')[0]
        low, high = bounds.get(key, (1, 2) if key == 'kappa' else default)
        arrays[name] = rng.uniform(low, high, prefix + tuple(shape)).astype(dtype)
    if operator == 'fdtd.yee_nonuniform_curl_3d':
        for axis, count in zip('xyz', shape):
            arrays['h' + axis] = (1 + .4 * np.sin(2*np.pi*np.arange(count)/count)).astype(dtype)
    if operator == 'fdtd.plane_wave_tfsf_3d':
        z = np.arange(shape[2])
        arrays['inc_e'] = np.sin(.1 * z).astype(dtype)
        arrays['inc_h'] = np.sin(.1 * (z + .5)).astype(dtype)
        p.update(k_lo=int(shape[2] > 2), k_hi=max(0, shape[2] - 1 - int(shape[2] > 2)))
    if operator == 'fdtd.multifrequency_dft_3d':
        arrays['phase'] = np.array([.1, .4, .8, 1.5], dtype=dtype)
    if operator == 'fdtd.yee_point_sampling_3d':
        count = max(1, int(np.prod(shape)) // 32)
        arrays['indices'] = rng.integers(0, shape, (count, 3), dtype=np.int64)
    if operator == 'fdtd.yee_field_interpolation_3d':
        count = max(1, int(np.prod(shape)) // 32)
        extent = np.array(shape) * p['spacing']
        arrays['points'] = rng.uniform(0, extent, (count, 3)).astype(dtype)
    if 'grad' in arrays:
        arrays['grad'][0] = -arrays['grad'][1:].sum(axis=0)
    return Case(str(tuple(shape)) + '/' + dtype.name + '/seed=' + str(seed), arrays, p)


def make_case(operator, shape, dtype, seed, custom=None):
    p = parameters(operator)
    p.update(custom or {})
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    if operator in CASE_MODULES:
        return CASE_MODULES[operator].make(shape, dtype, seed, p)
    if operator in BASIC:
        return _basic_case(operator, shape, dtype, seed, p, rng)
    if canonical(operator) in (YEE, MAG, DIV, CUR, CURL_F, CURL_B):
        if dtype.name not in DTYPES[YEE] or len(shape) != 3:
            raise ValueError('expected a 3D real workload')
        dims = (3, *shape)
        def sample(lo, hi):
            value = rng.random(dims, dtype=dtype)
            value *= hi - lo
            value += lo
            return value
        arrays = dict(e=sample(-1, 1), h=sample(-1, 1))
        if canonical(operator) in (CURL_F, CURL_B,):
            arrays = dict(field=arrays["e"])
        elif canonical(operator) == DIV:
            arrays = dict(h=arrays['h'], mu=sample(1, 4))
        elif canonical(operator) == MAG:
            arrays['mu'] = sample(1, 4)
        else:
            arrays.update(epsilon=sample(1, 4), sigma=sample(0, 0.5))
        if canonical(operator) == CUR:
            arrays['j'] = sample(-1, 1)
        return Case(str(tuple(shape)) + '/' + dtype.name + '/seed=' + str(seed), arrays, p)
    if dtype not in (np.dtype('complex64'), np.dtype('complex128')):
        raise ValueError('expected complex64 or complex128')
    real = np.float32 if dtype == np.complex64 else np.float64
    field = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    arrays = dict(u=field.astype(dtype), sigma=rng.uniform(0, 0.5, size=shape).astype(real),
                  epsilon=rng.uniform(1, 4, size=shape).astype(real))
    return Case(str(tuple(shape)) + '/' + dtype.name + '/seed=' + str(seed), arrays, p)


def validation_cases(operator):
    operator = canonical(operator)
    shapes = ([(1, 1, 1), (1, 2, 3), (3, 1, 5), (5, 7, 1), (17, 19, 23)]
              if operator in (YEE, MAG, DIV, CUR, CURL_F, CURL_B) else [(1, 1), (2, 7), (9, 5)])
    if operator in BASIC:
        shapes = [(1,), (17,), (257,)] if BASIC[operator][1] == 1 else [(1, 1, 1), (1, 2, 3), (17, 19, 23)]
    if operator in CASE_MODULES:
        shapes = CASE_MODULES[operator].SMALL
    return [make_case(operator, shape, dtype, 719 + i)
            for dtype in DTYPES[operator] for i, shape in enumerate(shapes)]

from .test.material import case_anisotropic_material_update as _anisotropic_material_update
CASE_MODULES['material.anisotropic_material_update'] = _anisotropic_material_update
DEFAULT_CASES['material.anisotropic_material_update'] = _anisotropic_material_update.CASES
DTYPES['material.anisotropic_material_update'] = _anisotropic_material_update.DTYPES
BASIC['material.anisotropic_material_update'] = ({}, len(_anisotropic_material_update.CASES[0]), _anisotropic_material_update.PARAMS)

from .test.material import case_conductive_medium_update as _conductive_medium_update
CASE_MODULES['material.conductive_medium_update'] = _conductive_medium_update
DEFAULT_CASES['material.conductive_medium_update'] = _conductive_medium_update.CASES
DTYPES['material.conductive_medium_update'] = _conductive_medium_update.DTYPES
BASIC['material.conductive_medium_update'] = ({}, len(_conductive_medium_update.CASES[0]), _conductive_medium_update.PARAMS)

from .test.material import case_debye_polarization_update as _debye_polarization_update
CASE_MODULES['material.debye_polarization_update'] = _debye_polarization_update
DEFAULT_CASES['material.debye_polarization_update'] = _debye_polarization_update.CASES
DTYPES['material.debye_polarization_update'] = _debye_polarization_update.DTYPES
BASIC['material.debye_polarization_update'] = ({}, len(_debye_polarization_update.CASES[0]), _debye_polarization_update.PARAMS)

from .test.material import case_drude_polarization_update as _drude_polarization_update
CASE_MODULES['material.drude_polarization_update'] = _drude_polarization_update
DEFAULT_CASES['material.drude_polarization_update'] = _drude_polarization_update.CASES
DTYPES['material.drude_polarization_update'] = _drude_polarization_update.DTYPES
BASIC['material.drude_polarization_update'] = ({}, len(_drude_polarization_update.CASES[0]), _drude_polarization_update.PARAMS)

from .test.material import case_lorentz_polarization_update as _lorentz_polarization_update
CASE_MODULES['material.lorentz_polarization_update'] = _lorentz_polarization_update
DEFAULT_CASES['material.lorentz_polarization_update'] = _lorentz_polarization_update.CASES
DTYPES['material.lorentz_polarization_update'] = _lorentz_polarization_update.DTYPES
BASIC['material.lorentz_polarization_update'] = ({}, len(_lorentz_polarization_update.CASES[0]), _lorentz_polarization_update.PARAMS)

from .test.material import case_nonlinear_kerr_update as _nonlinear_kerr_update
CASE_MODULES['material.nonlinear_kerr_update'] = _nonlinear_kerr_update
DEFAULT_CASES['material.nonlinear_kerr_update'] = _nonlinear_kerr_update.CASES
DTYPES['material.nonlinear_kerr_update'] = _nonlinear_kerr_update.DTYPES
BASIC['material.nonlinear_kerr_update'] = ({}, len(_nonlinear_kerr_update.CASES[0]), _nonlinear_kerr_update.PARAMS)

from .test.fem import case_edge_element_mass_matrix as _edge_element_mass_matrix
CASE_MODULES['fem.edge_element_mass_matrix'] = _edge_element_mass_matrix
DEFAULT_CASES['fem.edge_element_mass_matrix'] = _edge_element_mass_matrix.CASES
DTYPES['fem.edge_element_mass_matrix'] = _edge_element_mass_matrix.DTYPES
BASIC['fem.edge_element_mass_matrix'] = ({}, len(_edge_element_mass_matrix.CASES[0]), _edge_element_mass_matrix.PARAMS)

from .test.fem import case_edge_element_stiffness_matrix as _edge_element_stiffness_matrix
CASE_MODULES['fem.edge_element_stiffness_matrix'] = _edge_element_stiffness_matrix
DEFAULT_CASES['fem.edge_element_stiffness_matrix'] = _edge_element_stiffness_matrix.CASES
DTYPES['fem.edge_element_stiffness_matrix'] = _edge_element_stiffness_matrix.DTYPES
BASIC['fem.edge_element_stiffness_matrix'] = ({}, len(_edge_element_stiffness_matrix.CASES[0]), _edge_element_stiffness_matrix.PARAMS)

from .test.fem import case_element_quadrature as _element_quadrature
CASE_MODULES['fem.element_quadrature'] = _element_quadrature
DEFAULT_CASES['fem.element_quadrature'] = _element_quadrature.CASES
DTYPES['fem.element_quadrature'] = _element_quadrature.DTYPES
BASIC['fem.element_quadrature'] = ({}, len(_element_quadrature.CASES[0]), _element_quadrature.PARAMS)

from .test.fem import case_nedelec_basis as _nedelec_basis
CASE_MODULES['fem.nedelec_basis'] = _nedelec_basis
DEFAULT_CASES['fem.nedelec_basis'] = _nedelec_basis.CASES
DTYPES['fem.nedelec_basis'] = _nedelec_basis.DTYPES
BASIC['fem.nedelec_basis'] = ({}, len(_nedelec_basis.CASES[0]), _nedelec_basis.PARAMS)

from .test.fem import case_nedelec_basis_curl as _nedelec_basis_curl
CASE_MODULES['fem.nedelec_basis_curl'] = _nedelec_basis_curl
DEFAULT_CASES['fem.nedelec_basis_curl'] = _nedelec_basis_curl.CASES
DTYPES['fem.nedelec_basis_curl'] = _nedelec_basis_curl.DTYPES
BASIC['fem.nedelec_basis_curl'] = ({}, len(_nedelec_basis_curl.CASES[0]), _nedelec_basis_curl.PARAMS)

from .test.fem import case_tetrahedral_basis_gradient as _tetrahedral_basis_gradient
CASE_MODULES['fem.tetrahedral_basis_gradient'] = _tetrahedral_basis_gradient
DEFAULT_CASES['fem.tetrahedral_basis_gradient'] = _tetrahedral_basis_gradient.CASES
DTYPES['fem.tetrahedral_basis_gradient'] = _tetrahedral_basis_gradient.DTYPES
BASIC['fem.tetrahedral_basis_gradient'] = ({}, len(_tetrahedral_basis_gradient.CASES[0]), _tetrahedral_basis_gradient.PARAMS)

from .test.fem import case_tetrahedral_jacobian as _tetrahedral_jacobian
CASE_MODULES['fem.tetrahedral_jacobian'] = _tetrahedral_jacobian
DEFAULT_CASES['fem.tetrahedral_jacobian'] = _tetrahedral_jacobian.CASES
DTYPES['fem.tetrahedral_jacobian'] = _tetrahedral_jacobian.DTYPES
BASIC['fem.tetrahedral_jacobian'] = ({}, len(_tetrahedral_jacobian.CASES[0]), _tetrahedral_jacobian.PARAMS)

from .test.linalg import case_block_jacobi as _block_jacobi
CASE_MODULES['linalg.block_jacobi'] = _block_jacobi
DEFAULT_CASES['linalg.block_jacobi'] = _block_jacobi.CASES
DTYPES['linalg.block_jacobi'] = _block_jacobi.DTYPES
BASIC['linalg.block_jacobi'] = ({}, len(_block_jacobi.CASES[0]), _block_jacobi.PARAMS)

from .test.linalg import case_complex_axpy as _complex_axpy
CASE_MODULES['linalg.complex_axpy'] = _complex_axpy
DEFAULT_CASES['linalg.complex_axpy'] = _complex_axpy.CASES
DTYPES['linalg.complex_axpy'] = _complex_axpy.DTYPES
BASIC['linalg.complex_axpy'] = ({}, len(_complex_axpy.CASES[0]), _complex_axpy.PARAMS)

from .test.linalg import case_complex_conjugate_transpose as _complex_conjugate_transpose
CASE_MODULES['linalg.complex_conjugate_transpose'] = _complex_conjugate_transpose
DEFAULT_CASES['linalg.complex_conjugate_transpose'] = _complex_conjugate_transpose.CASES
DTYPES['linalg.complex_conjugate_transpose'] = _complex_conjugate_transpose.DTYPES
BASIC['linalg.complex_conjugate_transpose'] = ({}, len(_complex_conjugate_transpose.CASES[0]), _complex_conjugate_transpose.PARAMS)

from .test.linalg import case_complex_csr_spmm as _complex_csr_spmm
CASE_MODULES['linalg.complex_csr_spmm'] = _complex_csr_spmm
DEFAULT_CASES['linalg.complex_csr_spmm'] = _complex_csr_spmm.CASES
DTYPES['linalg.complex_csr_spmm'] = _complex_csr_spmm.DTYPES
BASIC['linalg.complex_csr_spmm'] = ({}, len(_complex_csr_spmm.CASES[0]), _complex_csr_spmm.PARAMS)

from .test.linalg import case_complex_csr_spmv as _complex_csr_spmv
CASE_MODULES['linalg.complex_csr_spmv'] = _complex_csr_spmv
DEFAULT_CASES['linalg.complex_csr_spmv'] = _complex_csr_spmv.CASES
DTYPES['linalg.complex_csr_spmv'] = _complex_csr_spmv.DTYPES
BASIC['linalg.complex_csr_spmv'] = ({}, len(_complex_csr_spmv.CASES[0]), _complex_csr_spmv.PARAMS)

from .test.linalg import case_complex_dot_product as _complex_dot_product
CASE_MODULES['linalg.complex_dot_product'] = _complex_dot_product
DEFAULT_CASES['linalg.complex_dot_product'] = _complex_dot_product.CASES
DTYPES['linalg.complex_dot_product'] = _complex_dot_product.DTYPES
BASIC['linalg.complex_dot_product'] = ({}, len(_complex_dot_product.CASES[0]), _complex_dot_product.PARAMS)

from .test.linalg import case_complex_residual as _complex_residual
CASE_MODULES['linalg.complex_residual'] = _complex_residual
DEFAULT_CASES['linalg.complex_residual'] = _complex_residual.CASES
DTYPES['linalg.complex_residual'] = _complex_residual.DTYPES
BASIC['linalg.complex_residual'] = ({}, len(_complex_residual.CASES[0]), _complex_residual.PARAMS)

from .test.linalg import case_complex_vector_norm as _complex_vector_norm
CASE_MODULES['linalg.complex_vector_norm'] = _complex_vector_norm
DEFAULT_CASES['linalg.complex_vector_norm'] = _complex_vector_norm.CASES
DTYPES['linalg.complex_vector_norm'] = _complex_vector_norm.DTYPES
BASIC['linalg.complex_vector_norm'] = ({}, len(_complex_vector_norm.CASES[0]), _complex_vector_norm.PARAMS)

from .test.linalg import case_diagonal_preconditioner as _diagonal_preconditioner
CASE_MODULES['linalg.diagonal_preconditioner'] = _diagonal_preconditioner
DEFAULT_CASES['linalg.diagonal_preconditioner'] = _diagonal_preconditioner.CASES
DTYPES['linalg.diagonal_preconditioner'] = _diagonal_preconditioner.DTYPES
BASIC['linalg.diagonal_preconditioner'] = ({}, len(_diagonal_preconditioner.CASES[0]), _diagonal_preconditioner.PARAMS)

from .test.linalg import case_sparse_matrix_assembly as _sparse_matrix_assembly
CASE_MODULES['linalg.sparse_matrix_assembly'] = _sparse_matrix_assembly
DEFAULT_CASES['linalg.sparse_matrix_assembly'] = _sparse_matrix_assembly.CASES
DTYPES['linalg.sparse_matrix_assembly'] = _sparse_matrix_assembly.DTYPES
BASIC['linalg.sparse_matrix_assembly'] = ({}, len(_sparse_matrix_assembly.CASES[0]), _sparse_matrix_assembly.PARAMS)

from .test.fdfd import case_complex_curl_3d as _complex_curl_3d
CASE_MODULES['fdfd.complex_curl_3d'] = _complex_curl_3d
DEFAULT_CASES['fdfd.complex_curl_3d'] = _complex_curl_3d.CASES
DTYPES['fdfd.complex_curl_3d'] = _complex_curl_3d.DTYPES
BASIC['fdfd.complex_curl_3d'] = ({}, len(_complex_curl_3d.CASES[0]), _complex_curl_3d.PARAMS)

from .test.fdfd import case_complex_divergence_3d as _complex_divergence_3d
CASE_MODULES['fdfd.complex_divergence_3d'] = _complex_divergence_3d
DEFAULT_CASES['fdfd.complex_divergence_3d'] = _complex_divergence_3d.CASES
DTYPES['fdfd.complex_divergence_3d'] = _complex_divergence_3d.DTYPES
BASIC['fdfd.complex_divergence_3d'] = ({}, len(_complex_divergence_3d.CASES[0]), _complex_divergence_3d.PARAMS)

from .test.fdfd import case_fdfd_adjoint_operator_3d as _fdfd_adjoint_operator_3d
CASE_MODULES['fdfd.fdfd_adjoint_operator_3d'] = _fdfd_adjoint_operator_3d
DEFAULT_CASES['fdfd.fdfd_adjoint_operator_3d'] = _fdfd_adjoint_operator_3d.CASES
DTYPES['fdfd.fdfd_adjoint_operator_3d'] = _fdfd_adjoint_operator_3d.DTYPES
BASIC['fdfd.fdfd_adjoint_operator_3d'] = ({}, len(_fdfd_adjoint_operator_3d.CASES[0]), _fdfd_adjoint_operator_3d.PARAMS)

from .test.fdfd import case_fdfd_mass_operator_3d as _fdfd_mass_operator_3d
CASE_MODULES['fdfd.fdfd_mass_operator_3d'] = _fdfd_mass_operator_3d
DEFAULT_CASES['fdfd.fdfd_mass_operator_3d'] = _fdfd_mass_operator_3d.CASES
DTYPES['fdfd.fdfd_mass_operator_3d'] = _fdfd_mass_operator_3d.DTYPES
BASIC['fdfd.fdfd_mass_operator_3d'] = ({}, len(_fdfd_mass_operator_3d.CASES[0]), _fdfd_mass_operator_3d.PARAMS)

from .test.fdfd import case_fdfd_pml_stretching_3d as _fdfd_pml_stretching_3d
CASE_MODULES['fdfd.fdfd_pml_stretching_3d'] = _fdfd_pml_stretching_3d
DEFAULT_CASES['fdfd.fdfd_pml_stretching_3d'] = _fdfd_pml_stretching_3d.CASES
DTYPES['fdfd.fdfd_pml_stretching_3d'] = _fdfd_pml_stretching_3d.DTYPES
BASIC['fdfd.fdfd_pml_stretching_3d'] = ({}, len(_fdfd_pml_stretching_3d.CASES[0]), _fdfd_pml_stretching_3d.PARAMS)

from .test.fdfd import case_fdfd_source_rhs_3d as _fdfd_source_rhs_3d
CASE_MODULES['fdfd.fdfd_source_rhs_3d'] = _fdfd_source_rhs_3d
DEFAULT_CASES['fdfd.fdfd_source_rhs_3d'] = _fdfd_source_rhs_3d.CASES
DTYPES['fdfd.fdfd_source_rhs_3d'] = _fdfd_source_rhs_3d.DTYPES
BASIC['fdfd.fdfd_source_rhs_3d'] = ({}, len(_fdfd_source_rhs_3d.CASES[0]), _fdfd_source_rhs_3d.PARAMS)

from .test.fdfd import case_frequency_field_recovery_3d as _frequency_field_recovery_3d
CASE_MODULES['fdfd.frequency_field_recovery_3d'] = _frequency_field_recovery_3d
DEFAULT_CASES['fdfd.frequency_field_recovery_3d'] = _frequency_field_recovery_3d.CASES
DTYPES['fdfd.frequency_field_recovery_3d'] = _frequency_field_recovery_3d.DTYPES
BASIC['fdfd.frequency_field_recovery_3d'] = ({}, len(_frequency_field_recovery_3d.CASES[0]), _frequency_field_recovery_3d.PARAMS)

from .test.fdfd import case_maxwell_curl_curl_3d as _maxwell_curl_curl_3d
CASE_MODULES['fdfd.maxwell_curl_curl_3d'] = _maxwell_curl_curl_3d
DEFAULT_CASES['fdfd.maxwell_curl_curl_3d'] = _maxwell_curl_curl_3d.CASES
DTYPES['fdfd.maxwell_curl_curl_3d'] = _maxwell_curl_curl_3d.DTYPES
BASIC['fdfd.maxwell_curl_curl_3d'] = ({}, len(_maxwell_curl_curl_3d.CASES[0]), _maxwell_curl_curl_3d.PARAMS)

from .test.fdfd import case_maxwell_operator_3d as _maxwell_operator_3d
CASE_MODULES['fdfd.maxwell_operator_3d'] = _maxwell_operator_3d
DEFAULT_CASES['fdfd.maxwell_operator_3d'] = _maxwell_operator_3d.CASES
DTYPES['fdfd.maxwell_operator_3d'] = _maxwell_operator_3d.DTYPES
BASIC['fdfd.maxwell_operator_3d'] = ({}, len(_maxwell_operator_3d.CASES[0]), _maxwell_operator_3d.PARAMS)

from .test.fem import case_fem_boundary_constraint as _fem_boundary_constraint
CASE_MODULES['fem.fem_boundary_constraint'] = _fem_boundary_constraint
DEFAULT_CASES['fem.fem_boundary_constraint'] = _fem_boundary_constraint.CASES
DTYPES['fem.fem_boundary_constraint'] = _fem_boundary_constraint.DTYPES
BASIC['fem.fem_boundary_constraint'] = ({}, len(_fem_boundary_constraint.CASES[0]), _fem_boundary_constraint.PARAMS)

from .test.fem import case_fem_field_recovery as _fem_field_recovery
CASE_MODULES['fem.fem_field_recovery'] = _fem_field_recovery
DEFAULT_CASES['fem.fem_field_recovery'] = _fem_field_recovery.CASES
DTYPES['fem.fem_field_recovery'] = _fem_field_recovery.DTYPES
BASIC['fem.fem_field_recovery'] = ({}, len(_fem_field_recovery.CASES[0]), _fem_field_recovery.PARAMS)

from .test.fem import case_fem_global_assembly as _fem_global_assembly
CASE_MODULES['fem.fem_global_assembly'] = _fem_global_assembly
DEFAULT_CASES['fem.fem_global_assembly'] = _fem_global_assembly.CASES
DTYPES['fem.fem_global_assembly'] = _fem_global_assembly.DTYPES
BASIC['fem.fem_global_assembly'] = ({}, len(_fem_global_assembly.CASES[0]), _fem_global_assembly.PARAMS)

from .test.fem import case_fem_matrix_free_apply as _fem_matrix_free_apply
CASE_MODULES['fem.fem_matrix_free_apply'] = _fem_matrix_free_apply
DEFAULT_CASES['fem.fem_matrix_free_apply'] = _fem_matrix_free_apply.CASES
DTYPES['fem.fem_matrix_free_apply'] = _fem_matrix_free_apply.DTYPES
BASIC['fem.fem_matrix_free_apply'] = ({}, len(_fem_matrix_free_apply.CASES[0]), _fem_matrix_free_apply.PARAMS)

from .test.geophysics import case_apparent_resistivity as _apparent_resistivity
CASE_MODULES['geophysics.apparent_resistivity'] = _apparent_resistivity
DEFAULT_CASES['geophysics.apparent_resistivity'] = _apparent_resistivity.CASES
DTYPES['geophysics.apparent_resistivity'] = _apparent_resistivity.DTYPES
BASIC['geophysics.apparent_resistivity'] = ({}, len(_apparent_resistivity.CASES[0]), _apparent_resistivity.PARAMS)

from .test.geophysics import case_impedance_tensor as _impedance_tensor
CASE_MODULES['geophysics.impedance_tensor'] = _impedance_tensor
DEFAULT_CASES['geophysics.impedance_tensor'] = _impedance_tensor.CASES
DTYPES['geophysics.impedance_tensor'] = _impedance_tensor.DTYPES
BASIC['geophysics.impedance_tensor'] = ({}, len(_impedance_tensor.CASES[0]), _impedance_tensor.PARAMS)

from .test.geophysics import case_phase_tensor as _phase_tensor
CASE_MODULES['geophysics.phase_tensor'] = _phase_tensor
DEFAULT_CASES['geophysics.phase_tensor'] = _phase_tensor.CASES
DTYPES['geophysics.phase_tensor'] = _phase_tensor.DTYPES
BASIC['geophysics.phase_tensor'] = ({}, len(_phase_tensor.CASES[0]), _phase_tensor.PARAMS)

from .test.geophysics import case_tipper_vector as _tipper_vector
CASE_MODULES['geophysics.tipper_vector'] = _tipper_vector
DEFAULT_CASES['geophysics.tipper_vector'] = _tipper_vector.CASES
DTYPES['geophysics.tipper_vector'] = _tipper_vector.DTYPES
BASIC['geophysics.tipper_vector'] = ({}, len(_tipper_vector.CASES[0]), _tipper_vector.PARAMS)

from .test.postprocess import case_electromagnetic_loss_density as _electromagnetic_loss_density
CASE_MODULES['postprocess.electromagnetic_loss_density'] = _electromagnetic_loss_density
DEFAULT_CASES['postprocess.electromagnetic_loss_density'] = _electromagnetic_loss_density.CASES
DTYPES['postprocess.electromagnetic_loss_density'] = _electromagnetic_loss_density.DTYPES
BASIC['postprocess.electromagnetic_loss_density'] = ({}, len(_electromagnetic_loss_density.CASES[0]), _electromagnetic_loss_density.PARAMS)

from .test.postprocess import case_field_magnitude_phase as _field_magnitude_phase
CASE_MODULES['postprocess.field_magnitude_phase'] = _field_magnitude_phase
DEFAULT_CASES['postprocess.field_magnitude_phase'] = _field_magnitude_phase.CASES
DTYPES['postprocess.field_magnitude_phase'] = _field_magnitude_phase.DTYPES
BASIC['postprocess.field_magnitude_phase'] = ({}, len(_field_magnitude_phase.CASES[0]), _field_magnitude_phase.PARAMS)

from .test.postprocess import case_near_to_far_field as _near_to_far_field
CASE_MODULES['postprocess.near_to_far_field'] = _near_to_far_field
DEFAULT_CASES['postprocess.near_to_far_field'] = _near_to_far_field.CASES
DTYPES['postprocess.near_to_far_field'] = _near_to_far_field.DTYPES
BASIC['postprocess.near_to_far_field'] = ({}, len(_near_to_far_field.CASES[0]), _near_to_far_field.PARAMS)

from .test.postprocess import case_radar_cross_section as _radar_cross_section
CASE_MODULES['postprocess.radar_cross_section'] = _radar_cross_section
DEFAULT_CASES['postprocess.radar_cross_section'] = _radar_cross_section.CASES
DTYPES['postprocess.radar_cross_section'] = _radar_cross_section.DTYPES
BASIC['postprocess.radar_cross_section'] = ({}, len(_radar_cross_section.CASES[0]), _radar_cross_section.PARAMS)

from .test.postprocess import case_s_parameter_extraction as _s_parameter_extraction
CASE_MODULES['postprocess.s_parameter_extraction'] = _s_parameter_extraction
DEFAULT_CASES['postprocess.s_parameter_extraction'] = _s_parameter_extraction.CASES
DTYPES['postprocess.s_parameter_extraction'] = _s_parameter_extraction.DTYPES
BASIC['postprocess.s_parameter_extraction'] = ({}, len(_s_parameter_extraction.CASES[0]), _s_parameter_extraction.PARAMS)

from .test.postprocess import case_surface_power_flux as _surface_power_flux
CASE_MODULES['postprocess.surface_power_flux'] = _surface_power_flux
DEFAULT_CASES['postprocess.surface_power_flux'] = _surface_power_flux.CASES
DTYPES['postprocess.surface_power_flux'] = _surface_power_flux.DTYPES
BASIC['postprocess.surface_power_flux'] = ({}, len(_surface_power_flux.CASES[0]), _surface_power_flux.PARAMS)
