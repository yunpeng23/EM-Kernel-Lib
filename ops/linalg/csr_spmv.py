def csr_rows(a, p, xp):
    out = xp.zeros(len(a['indptr']) - 1, dtype=a['data'].dtype)
    # Row boundaries are CPU metadata; no per-row device->host transfer.
    for row, (start, end) in enumerate(zip(p['rowptr'][:-1], p['rowptr'][1:])):
        out[row] = xp.sum(a['data'][start:end] * a['x'][a['indices'][start:end]])
    return out


def csr_segmented(a, p, xp):
    out = xp.zeros(len(a['indptr']) - 1, dtype=a['data'].dtype)
    if a['data'].size:
        rows = xp.asarray(p['nonempty_rows'])
        starts = a['indptr'][rows]
        out[rows] = xp.add.reduceat(a['data'] * a['x'][a['indices']], starts)
    return out


def library_baseline():
    from cupyx.scipy.sparse import csr_matrix
    cached = {'arrays': None, 'matrix': None}

    def sparse_library(a, p):
        if cached['arrays'] is not a:
            cached['matrix'] = csr_matrix((a['data'], a['indices'], a['indptr']), shape=p['shape'])
            cached['arrays'] = a
        return cached['matrix'].dot(a['x'])
    return sparse_library
