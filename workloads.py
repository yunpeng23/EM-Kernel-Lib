"""Deterministic workloads, strict task configuration and small held-out cases."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np
from emkernels.registry.candidates import OPERATORS, TE, canonical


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
DEFAULT_CASES = {TE: ((512, 512), (2048, 2048), (4096, 4096))}


def development_task(operator, backend, overrides=None):
    operator = canonical(operator)
    data = dict(overrides or {})
    if canonical(data.get('operator', operator)) != operator:
        raise ValueError('benchmark task belongs to a different operator')
    data.update(operator=operator, backend=backend)
    data.setdefault('name', operator.split('.')[-1])
    data.setdefault('seed', 20261216)
    data.setdefault('dtype', 'float32' if operator == 'yee_e' else 'complex64')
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
    expected = ('float32', 'float64') if s['operator'] == 'yee_e' else ('complex64', 'complex128')
    if s['dtype'] not in expected:
        raise ValueError('dtype not supported for operator')
    if type(s['seed']) is not int or not 0 <= s['seed'] < 2**32:
        raise ValueError('seed must be a nonnegative 32-bit integer')
    if type(s.get('device', 0)) is not int or s.get('device', 0) < 0:
        raise ValueError('invalid logical CUDA device')
    if not isinstance(s['cases'], list) or not 1 <= len(s['cases']) <= 8:
        raise ValueError('one to eight cases required')
    for shape in s['cases']:
        dim = {TE: 2, 'yee_e': 3, 'csr_spmv': 2}[s['operator']]
        if not isinstance(shape, list) or len(shape) != dim:
            raise ValueError('case dimensions invalid')
        for size in shape:
            positive(size, 'case dimension', True, 1000000)
        if math.prod(shape) > (4096**2 if s['operator'] == TE else 2000000):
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
    if len(defaults.get('spacing', [])) != {TE: 2, 'yee_e': 3, 'csr_spmv': 0}[s['operator']]:
        raise ValueError('invalid spacing')
    for step in defaults.get('spacing', []):
        positive(step, 'spacing')
    for k in ('mu', 'dt'):
        if k in defaults:
            positive(defaults[k], k)
    if 'omega' in defaults and (type(defaults['omega']) not in (int, float) or
                                not math.isfinite(defaults['omega']) or defaults['omega'] < 0):
        raise ValueError('omega must be finite and nonnegative')


def parameters(operator):
    operator = canonical(operator)
    return {TE: dict(spacing=[0.7, 1.3], omega=0.8, mu=1.2),
            'yee_e': dict(spacing=[0.7, 1.1, 0.9], dt=0.04),
            'csr_spmv': {}}[operator]


def make_case(operator, shape, dtype, seed, custom=None):
    operator = canonical(operator)
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    real = np.float32 if dtype in (np.dtype('float32'), np.dtype('complex64')) else np.float64
    def values(size):
        x = rng.normal(size=size)
        if dtype.kind == 'c':
            x = x + 1j * rng.normal(size=size)
        return x.astype(dtype)
    p = parameters(operator)
    p.update(custom or {})
    if operator == 'csr_spmv':
        rows, average = shape
        columns = max(1, rows + 3)
        counts = rng.integers(0, 2 * average + 1, size=rows, dtype=np.int64)
        ptr = np.r_[np.int64(0), np.cumsum(counts)]
        a = dict(data=values(int(ptr[-1])), indices=rng.integers(columns, size=int(ptr[-1]), dtype=np.int64),
                 indptr=ptr, x=values(columns))
        p.update(shape=(rows, columns), rowptr=ptr.tolist(), nonempty_rows=np.flatnonzero(counts).tolist())
    elif operator == TE:
        a = dict(u=values(shape), sigma=rng.uniform(0, 0.5, size=shape).astype(real),
                 epsilon=rng.uniform(1, 4, size=shape).astype(real))
    else:
        full = (3,) + tuple(shape)
        a = dict(e=values(full), h=values(full), sigma=rng.uniform(0, 0.5, size=full).astype(real),
                 epsilon=rng.uniform(1, 4, size=full).astype(real))
    return Case(str(tuple(shape)) + '/' + dtype.name + '/seed=' + str(seed), a, p)


def validation_cases(operator):
    operator = canonical(operator)
    cases = []
    shapes = {TE: [(1, 1), (2, 7), (9, 5)],
              'yee_e': [(1, 2, 3), (3, 1, 5), (5, 4, 7)],
              'csr_spmv': [(1, 1), (17, 3), (33, 7)]}[operator]
    dtypes = ('float32', 'float64') if operator == 'yee_e' else ('complex64', 'complex128')
    for dtype in dtypes:
        for i, shape in enumerate(shapes):
            cases.append(make_case(operator, shape, dtype, 719 + i))
    if operator == 'csr_spmv':
        a = dict(data=np.array([], dtype=np.complex128), indices=np.array([], dtype=np.int64),
                 indptr=np.array([0, 0, 0, 0], dtype=np.int64), x=np.zeros(4, dtype=np.complex128))
        cases.append(Case('all-empty-rows', a, dict(shape=(3, 4), rowptr=[0, 0, 0, 0], nonempty_rows=[])))
        # Empty rows between nonempty rows, duplicates, unsorted columns, cancellation.
        a = dict(data=np.array([1+2j, 3-1j, -1-2j, 2j], dtype=np.complex128),
                 indices=np.array([2, 0, 2, 1], dtype=np.int64),
                 indptr=np.array([0, 3, 3, 4, 4], dtype=np.int64), x=np.array([1j, 2, 3j], dtype=np.complex128))
        cases.append(Case('duplicates-empty-unsorted', a, dict(shape=(4, 3), rowptr=[0, 3, 3, 4, 4], nonempty_rows=[0, 2])))
    return cases
