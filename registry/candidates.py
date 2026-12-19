"""Portable baselines and registered candidate mechanisms (NumPy or CuPy)."""
from dataclasses import dataclass
from pathlib import Path
from emkernels.registry import get_operator, list_operators, registration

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
    name = canonical(operator)
    items = []
    for key, description in registration(name).implementations(backend.name).items():
        call = get_operator(name, backend.name, key)
        items.append(Candidate(key, description, lambda a, p, fn=call: fn(**a, **p)))
    return items


OPERATORS = tuple(list_operators())
