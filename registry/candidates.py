"""Portable baselines and registered candidate mechanisms (NumPy or CuPy)."""
from dataclasses import dataclass
from pathlib import Path
from emkernels.registry import get_operator, list_operators, registration

TE = 'fdfd.scalar_transverse_electric_2d'
YEE = 'fdtd.yee_electric_field_update_3d'
DIV = 'fdtd.yee_magnetic_flux_divergence_3d'
CUR = 'fdtd.yee_electric_field_update_with_current_3d'
TM = 'fdfd.scalar_transverse_magnetic_2d'
CURL_F = 'fdtd.yee_curl_forward_3d'
CURL_B = 'fdtd.yee_curl_backward_3d'
MAG = 'fdtd.yee_magnetic_field_update_3d'


def project_path(name):
    for op in OPERATORS:
        if canonical(name) in (op, op.split('.')[-1]):
            return Path(*op.split('.'))
    return Path(name)


def canonical(name):
    return TE if name == 'te2d' else name


@dataclass
class Candidate:
    name: str
    mechanism: str
    run: object


def candidates(operator, backend):
    name = canonical(operator)
    items = []
    for key, description in registration(name).implementations(backend.name).items():
        call = get_operator(name, backend.name, key)
        items.append(Candidate(key, description, lambda a, p, fn=call: fn(**a, **p)))
    return items


OPERATORS = tuple(list_operators())
