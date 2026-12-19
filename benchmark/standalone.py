"""Single-implementation smoke benchmark for a standalone library checkout."""
import argparse
from statistics import median
from time import perf_counter

import numpy as np

from ..registry import get_operator, registration
from ..test.validation import resolve
from ..workloads import development_task, make_case


def run(operator):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['numpy', 'cuda'], default='cuda')
    parser.add_argument('--shape', type=int, nargs='+', action='append')
    parser.add_argument('--implementation')
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=9)
    parser.add_argument('--batch', type=int, default=10)
    args = parser.parse_args()
    settings = dict(warmup=args.warmup, repeats=args.repeats, batch=args.batch)
    inputs = dict(device=args.device, measurement=settings)
    if args.shape:
        inputs['cases'] = args.shape
    task = development_task(operator, args.backend, inputs)
    name = args.implementation or registration(operator).defaults[args.backend]
    call = get_operator(operator, args.backend, name)
    gpu = args.backend == 'cuda'
    xp = np
    if gpu:
        import cupy as xp
        xp.cuda.Device(args.device).use()
        stream = xp.cuda.get_current_stream()
        start, end = xp.cuda.Event(), xp.cuda.Event()

    for index, shape in enumerate(task['cases']):
        case = make_case(operator, shape, task['dtype'], task['seed'] + index)
        expected = resolve(operator)(case.arrays, case.params)
        arrays = {key: xp.asarray(x) for key, x in case.arrays.items()}
        result = call(**arrays, **case.params)
        actual = xp.asnumpy(result) if gpu else result
        if actual.dtype != expected.dtype or actual.shape != expected.shape or not np.isfinite(actual).all():
            raise ValueError('invalid result')
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-5)
        del result, actual, expected
        for _ in range(args.warmup):
            call(**arrays, **case.params)
        host, device = [], []
        for _ in range(args.repeats):
            if gpu:
                stream.synchronize()
                start.record()
            then = perf_counter()
            for _ in range(args.batch):
                result = call(**arrays, **case.params)
            if gpu:
                end.record()
                end.synchronize()
            host.append((perf_counter() - then) * 1e6 / args.batch)
            if gpu:
                device.append(xp.cuda.get_elapsed_time(start, end) * 1000 / args.batch)
        print(case.name, name, f'host_us={median(host):.3f}',
              f'event_us={median(device):.3f}' if gpu else '')
        del arrays, result, case
    return 0
