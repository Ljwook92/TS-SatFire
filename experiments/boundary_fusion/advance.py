"""Past-only outward displacement, component-local ordinary kriging and variance."""

import numpy as np
from scipy.ndimage import label, binary_erosion
from scipy.optimize import least_squares
from scipy.spatial import cKDTree, distance
from scipy.linalg import cho_factor, cho_solve


def samples(old, current, xy):
    """Displacement at today's outer edge, supported only on components with prior fire."""
    if np.any(old & ~current):
        raise ValueError("Cumulative record receded")
    components, _ = label(current, structure=np.ones((3, 3)))
    edge = current & ~binary_erosion(current, structure=np.ones((3, 3)), border_value=0)
    pieces = []
    for k in np.unique(components[old]):
        selected = edge & (components == k)
        p = xy[selected]
        dis, _ = cKDTree(xy[old & (components == k)]).query(p)
        r, c = np.nonzero(selected)
        _, ids = np.unique(
            (r // 4) * ((old.shape[1] + 3) // 4) + c // 4, return_inverse=True
        )
        counts = np.bincount(ids)
        centers = np.stack([np.bincount(ids, weights=q) / counts for q in p.T], axis=1)
        values = np.bincount(ids, weights=dis) / counts
        pieces.append((k, centers, values))
    return components, edge, pieces


def fit_variogram(pieces_per_day):
    rng = np.random.default_rng(4211)
    bins = np.arange(0, 8.5, 0.5)
    sums = np.zeros(len(bins) - 1)
    counts = np.zeros_like(sums)
    for pieces in pieces_per_day:
        for _, p, v in pieces:
            if len(p) < 2:
                continue
            ix = rng.choice(len(p), min(40, len(p)), replace=False)
            h = distance.pdist(p[ix])
            gamma = 0.5 * distance.pdist(v[ix, None], "sqeuclidean")
            counts += np.histogram(h, bins)[0]
            sums += np.histogram(h, bins, weights=gamma)[0]
    ok = counts > 0
    if ok.sum() < 3 or not sums.any():
        raise ValueError("Insufficient historical training displacements for variogram")
    h = ((bins[:-1] + bins[1:]) / 2)[ok]
    empirical = sums[ok] / counts[ok]

    def errors(x):
        sill, length, nugget = x
        return np.sqrt(counts[ok] / counts.max()) * (
            nugget + sill * (-np.expm1(-h / length)) - empirical
        )

    return least_squares(
        errors, [0.2, 2.0, 0.05], bounds=([1e-6, 0.05, 1e-6], [100, 50, 100])
    ).x


def fields(old, current, xy, params):
    """Observed nearest-edge advance, support flag, ordinary kriging, variance; km / km²."""
    comp, edge, pieces = samples(old, current, xy)
    out = np.zeros((4, *current.shape), np.float32)
    if not pieces:
        return out
    all_edge = xy[edge]
    dist, nearest = cKDTree(all_edge).query(xy.reshape(-1, 2))
    ids = comp[edge][nearest].reshape(current.shape)
    sill, length, nugget = params
    for k, p, v in pieces:
        use = (~current) & (dist.reshape(current.shape) <= 4) & (ids == k)
        if not use.any():
            continue
        q = xy[use]
        _, idx = cKDTree(p).query(q, k=list(range(1, min(8, len(p)) + 1)))
        out[0, use], out[1, use] = v[idx[:, 0]], 1
        neighborhoods, inverse = np.unique(
            np.sort(idx, axis=1), axis=0, return_inverse=True
        )
        mean, var = np.empty(len(q)), np.empty(len(q))
        order = np.argsort(inverse, kind="stable")
        for subset, members in zip(
            neighborhoods, np.split(order, np.cumsum(np.bincount(inverse))[:-1])
        ):
            points = p[subset]
            cov = sill * np.exp(-distance.cdist(points, points) / length)
            cov.flat[:: len(points) + 1] += nugget
            cf = cho_factor(cov)
            cross = sill * np.exp(-distance.cdist(points, q[members]) / length)
            raw = cho_solve(cf, cross)
            one = cho_solve(cf, np.ones(len(points)))
            correction = (1 - raw.sum(0)) / one.sum()
            weights = raw + one[:, None] * correction
            mean[members] = v[subset] @ weights
            var[members] = sill - (raw * cross).sum(0) + correction**2 * one.sum()
        out[2, use], out[3, use] = mean, np.maximum(var, 0.0)
    return out
