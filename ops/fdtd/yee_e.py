def backward(x, axis, spacing, xp, sliced=False):
    if not sliced:
        return (x - xp.roll(x, 1, axis=axis)) / spacing
    out = xp.empty_like(x)
    now, before = [slice(None)] * x.ndim, [slice(None)] * x.ndim
    now[axis], before[axis] = slice(1, None), slice(None, -1)
    out[tuple(now)] = (x[tuple(now)] - x[tuple(before)]) / spacing
    now[axis], before[axis] = 0, -1
    out[tuple(now)] = (x[tuple(now)] - x[tuple(before)]) / spacing
    return out


def yee(a, p, xp, sliced=False):
    out = xp.empty_like(a['e'])
    loss = a['sigma'] * p['dt'] / 2
    for c in range(3):
        b, d = (c + 1) % 3, (c + 2) % 3
        curl = backward(a['h'][d], b, p['spacing'][b], xp, sliced)
        curl -= backward(a['h'][b], d, p['spacing'][d], xp, sliced)
        out[c] = ((a['epsilon'][c] - loss[c]) * a['e'][c] + p['dt'] * curl) / (a['epsilon'][c] + loss[c])
    return out
