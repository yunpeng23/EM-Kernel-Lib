"""Portable baselines and registered candidate mechanisms (NumPy or CuPy)."""
from dataclasses import dataclass
from pathlib import Path
from emkernels.registry import get_operator, registration

TE = 'fdfd.scalar_transverse_electric_2d'


def project_path(name):
    if canonical(name) in (TE, TE.split('.')[1]):
        return Path(*TE.split('.'))
    return Path(name)


def canonical(name):
    return TE if name == 'te2d' else name


@dataclass
class Candidate:
    name: str
    mechanism: str
    run: object


def candidates(operator, backend):
    xp = backend.xp
    if canonical(operator) == TE:
        items = []
        for key, description in registration(TE).implementations(backend.name).items():
            call = get_operator(TE, backend.name, key)
            items.append(Candidate(key, description, lambda a, p, fn=call: fn(**a, **p)))
        return items
    if operator == 'yee_e':
        from emkernels.ops.fdtd.yee_e import yee
        items = [Candidate('array_roll', 'Component-wise backward curl baseline', lambda a, p: yee(a, p, xp)),
                 Candidate('array_slices', 'Backward differences through slices', lambda a, p: yee(a, p, xp, True))]
    elif operator == 'csr_spmv':
        from emkernels.ops.linalg.csr_spmv import library_baseline, csr_rows, csr_segmented
        if backend.name == 'cuda':
            items = [Candidate('cusparse', 'CuPy sparse library baseline; resident matrix prepared during warmup', library_baseline())]
        else:
            items = [Candidate('row_dot', 'Per-row array reduction baseline', lambda a, p: csr_rows(a, p, xp)),
                     Candidate('segmented', 'Gather and segmented sum, skipping empty rows', lambda a, p: csr_segmented(a, p, xp))]
    else:
        raise ValueError('unknown operator: ' + operator)
    if backend.name == 'cuda':
        from emkernels.ops.cuda_launch import raw_candidate
        for block in (64, 128, 256, 512):
            items.append(Candidate('cuda_b' + str(block), 'Fused CUDA kernel; block size ' + str(block),
                                   raw_candidate(xp, operator, block)))
    return items


OPERATORS = ('csr_spmv', TE, 'yee_e')
