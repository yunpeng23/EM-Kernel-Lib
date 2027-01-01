"""Reference comparisons and independent discrete-physics checks."""
import hashlib
import numpy as np
from emkernels.test.fdfd.test_scalar_transverse_electric_2d import cpu_reference as te2d
from emkernels.registry.candidates import TE, YEE, MAG, DIV, CUR, TM, CURL_F, CURL_B, canonical
from emkernels.test.fdtd.test_yee_electric_field_update_3d import cpu_reference as yee_reference, physical_checks
from emkernels.test.fdtd.test_yee_magnetic_field_update_3d import cpu_reference as magnetic_reference, physical_checks as magnetic_checks
from emkernels.workloads import BASIC, make_case, validation_cases


from emkernels.test.fdtd import test_yee_magnetic_flux_divergence_3d as div_checks


from emkernels.test.fdtd import test_yee_electric_field_update_with_current_3d as cur_checks


from emkernels.test.fdfd import test_scalar_transverse_magnetic_2d as tm_checks


from emkernels.test.fdtd import test_yee_curl_forward_3d as curl_f_checks


from emkernels.test.fdtd import test_yee_curl_backward_3d as curl_b_checks


def fingerprint(arrays, backend):
    return {k: hashlib.sha256(backend.to_host(v).tobytes()).hexdigest() for k, v in arrays.items()}


def check(candidate, case, backend, expected=None):
    if canonical(backend.operator) == YEE:
        if (not all(np.isfinite(a).all() for a in case.arrays.values())
                or np.min(case.arrays['epsilon']) <= 0 or np.min(case.arrays['sigma']) < 0):
            raise ValueError('invalid field or material samples')
    if canonical(backend.operator) == MAG and (not all(np.isfinite(a).all() for a in case.arrays.values()) or np.min(case.arrays["mu"]) <= 0):
        raise ValueError("invalid field or material samples")
    if canonical(backend.operator) == DIV:
        if not all(np.isfinite(v).all() for v in case.arrays.values()) or np.min(case.arrays["mu"]) <= 0:
            raise ValueError('invalid field or material samples')
    if canonical(backend.operator) == CUR:
        if not all(np.isfinite(v).all() for v in case.arrays.values()) or np.min(case.arrays["epsilon"]) <= 0 or np.min(case.arrays["sigma"]) < 0:
            raise ValueError('invalid field or material samples')
    if canonical(backend.operator) == TM:
        if not all(np.isfinite(v).all() for v in case.arrays.values()) or np.min(case.arrays["epsilon"]) <= 0 or np.min(case.arrays["sigma"]) < 0:
            raise ValueError('invalid field or material samples')
    if canonical(backend.operator) == CURL_F:
        if not all(np.isfinite(v).all() for v in case.arrays.values()):
            raise ValueError('invalid field or material samples')
    if canonical(backend.operator) == CURL_B:
        if not all(np.isfinite(v).all() for v in case.arrays.values()):
            raise ValueError('invalid field or material samples')
    if backend.operator in BASIC and 'psi_' in ' '.join(case.arrays):
        for key, val in case.arrays.items():
            if (not np.isfinite(val).all()
                    or key in ('epsilon', 'mu') and val.min() <= 0
                    or key == 'sigma' and val.min() < 0
                    or key.startswith('kappa_') and val.min() < 1
                    or key.startswith('b_') and (val.min() < 0 or val.max() > 1)):
                raise ValueError('invalid CPML input: ' + key)
    arrays = backend.prepare(case.arrays)
    before = fingerprint(arrays, backend)
    if expected is None:
        expected = resolve(backend.operator)(case.arrays, case.params)
    out = candidate.run(arrays, case.params)
    backend.sync()
    if isinstance(expected, tuple):
        if not isinstance(out, tuple) or len(out) != len(expected) or not expected:
            raise ValueError('invalid output tuple')
        if fingerprint(arrays, backend) != before:
            raise ValueError('candidate mutated its inputs')
        # Sparse assembly only permutes entries. Values and indices must match exactly.
        for i, (component, target) in enumerate(zip(out, expected)):
            for array in (*arrays.values(), *out[:i]):
                if backend.xp.may_share_memory(component, array):
                    raise ValueError('tuple output aliases another array')
            actual = backend.to_host(component)
            if actual.dtype != target.dtype or not np.isfinite(actual).all():
                raise ValueError('invalid output component')
            np.testing.assert_array_equal(actual, target, strict=True)
        return dict(case=case.name, passed=True, max_abs_error=0.0, rtol=0, atol=0)
    actual = backend.to_host(out)
    if fingerprint(arrays, backend) != before:
        raise ValueError('candidate mutated its inputs')
    for array in arrays.values():
        if backend.xp.may_share_memory(out, array):
            raise ValueError('output aliases input')
    if actual.shape != expected.shape or actual.dtype != expected.dtype or not np.isfinite(actual).all():
        raise ValueError('output shape, dtype or finiteness violated')
    low = actual.dtype in (np.dtype('float32'), np.dtype('complex64'))
    rtol, atol = (3e-5, 3e-5) if low else (2e-12, 2e-12)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
    return dict(case=case.name, passed=True, max_abs_error=float(np.max(np.abs(actual - expected), initial=0)),
                rtol=rtol, atol=atol)


def required_physics(operator):
    cases = list(physical_cases(operator))
    if not cases:
        raise ValueError('missing physical cases for ' + operator)
    return cases


def _basic_test(operator):
    from importlib import import_module
    category, name = operator.split('.')
    return import_module(f'{__package__}.{category}.test_{name}')


def physical_cases(operator):
    if operator in BASIC:
        yield from _basic_test(operator).physical_checks()
        return
    if canonical(operator) == CURL_B:
        yield from curl_b_checks.physical_checks()
        return
    if canonical(operator) == CURL_F:
        yield from curl_f_checks.physical_checks()
        return
    if canonical(operator) == TM:
        yield from tm_checks.physical_checks()
        return
    if canonical(operator) == CUR:
        yield from cur_checks.physical_checks()
        return
    if canonical(operator) == DIV:
        yield from div_checks.physical_checks()
        return
    if canonical(operator) == MAG:
        yield from magnetic_checks()
    elif canonical(operator) == YEE:
        yield from physical_checks()
    elif canonical(operator) == TE:
        for mode in ((0, 0), (2, 3), (4, 5)):
            case = make_case(operator, (8, 10), 'complex128', 801)
            i, k = np.indices((8, 10))
            case.arrays['u'][:] = np.exp(2j * np.pi * (mode[0] * i / 8 + mode[1] * k / 10))
            case.arrays['sigma'][:] = 0.25
            case.arrays['epsilon'][:] = 2
            p = case.params
            eigen = 4 * (np.sin(np.pi * mode[0] / 8)**2 / p['spacing'][0]**2 +
                         np.sin(np.pi * mode[1] / 10)**2 / p['spacing'][1]**2)
            mass = 1j * p['omega'] * p['mu'] * 0.25 - p['omega']**2 * p['mu'] * 2
            case.name = 'discrete-Fourier-' + str(mode)
            yield case, (eigen + mass) * case.arrays['u']


def validate(candidate, operator, backend):
    backend.operator = operator
    results = [check(candidate, case, backend) for case in validation_cases(operator)]
    results.extend(check(candidate, case, backend, expected) for case, expected in required_physics(operator))
    return results


def resolve(operator):
    if operator in BASIC:
        return _basic_test(operator).cpu_reference
    if canonical(operator) == CURL_B:
        return curl_b_checks.cpu_reference
    if canonical(operator) == CURL_F:
        return curl_f_checks.cpu_reference
    if canonical(operator) == TM:
        return tm_checks.cpu_reference
    if canonical(operator) == CUR:
        return cur_checks.cpu_reference
    if canonical(operator) == DIV:
        return div_checks.cpu_reference
    if canonical(operator) == MAG:
        return lambda arrays, params: magnetic_reference(arrays["e"], arrays["h"], arrays["mu"], params["spacing"], params["dt"])
    if canonical(operator) == YEE:
        return yee_reference
    if canonical(operator) != TE:
        raise ValueError('unknown operator: ' + operator)
    return te2d


def validate_routes(registry, operator, backend, selected):
    """Additional public-entry checks on experimental packages before timing."""
    if canonical(operator) != MAG or backend.name != 'cuda':
        return []
    from emkernels.registry.candidates import Candidate
    from emkernels.test.fdtd.test_yee_magnetic_field_update_3d import check_legacy_dispatch
    backend.operator = operator
    results = []
    for key in dict.fromkeys(('default', 'cuda_b256', selected)):
        call = registry.get_operator(operator, backend.name, key)
        def invoke(arrays, params):
            if key == 'cuda_b256':
                return check_legacy_dispatch(call, arrays, params)
            return call(**arrays, **params)
        target = Candidate(key, 'public route', invoke)
        # Exercise the large branch of size-dependent dispatch as well.
        large = make_case(operator, (65, 65, 65), 'float32', 1711)
        large.name = 'magnetic-above-64-cubed'
        for case, expected in required_physics(operator) + [(large, None)]:
            results.append(dict(route=key, **check(target, case, backend, expected)))
    return results
