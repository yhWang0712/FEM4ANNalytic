"""Reproducible seven-body DOE, dimensions in mm. No modal labels used."""
from dataclasses import replace

import numpy as np
from scipy.spatial.distance import pdist

from populated import CENTERS, GAP, PACKAGES, PITCH


SEED = 20261228
SPLITS = ["train"]*14 + ["validation"]*3 + ["test"]*3


def axis(length):
    # Keep the pitch at every pad fixed. Absorb excess length at the two margins.
    n = int(np.floor((length-20)/PITCH))
    a = (np.arange(n+1)-n/2)*PITCH
    a[[0, -1]] = [10-length/2, length/2-10]
    return a


def centers(length, width):
    result = CENTERS.copy()
    result[:, :2] = np.sign(result[:, :2]) * (np.array([length, width])/2-5)*.001
    return result


def geometries(rng):
    # Latin hypercube with endpoints. Maximise spacing even after swapping X and Y.
    best = -1
    for _ in range(5000):
        z = np.column_stack([rng.permutation(20) for _ in range(3)])/19
        if np.any(z[:, 0] == z[:, 1]):
            continue
        if np.max(abs(np.corrcoef(z.T)-np.eye(3))) > .18:
            continue
        canonical = np.column_stack([np.sort(z[:, :2]), z[:, 2]])
        score = min(pdist(canonical).min(), pdist(z[:, :2]).min())
        if score > best:
            best, design = score, z
    # Balance the three marginal distributions before assigning validation and test.
    def imbalance(order):
        return sum(np.square(np.sort(design[ix], axis=0) - np.array([[.12], [.5], [.88]])).sum()
                   for ix in (order[14:17], order[17:]))

    order = min((rng.permutation(20) for _ in range(3000)), key=imbalance)
    return np.round(design[order] * [60, 60, 18] + [100, 100, 22], 3)


def options(length, width, height):
    axes = [axis(length), axis(width)]
    # The outermost terminal is one pitch from the package center. Its five-node
    # cross must not use the stretched edge cell, even on the smallest board.
    pos = np.array(np.meshgrid(*[a[3:-3] for a in axes])).reshape(2, -1).T
    sizes = np.array([p.size for p in PACKAGES])
    if 13 + GAP + sizes[:, 2].max() > height-2:
        raise ValueError("Lid collision")
    return [pos[np.all(abs(pos)+size[:2]/2 <= np.array([length, width])/2-10, axis=1)]
            for size in sizes]


def design():
    rng = np.random.default_rng(SEED)
    dims = geometries(rng)
    half = np.array([pkg.size[:2] for pkg in PACKAGES])/2
    rows = []
    for i, (length, width, height) in enumerate(dims):
        choices = options(length, width, height)
        for j in range(5):
            xy = np.empty((5, 2))
            sequence = [4, 2, 3, 0, 1]
            for step, k in enumerate(sequence):
                candidates = choices[k]
                for other in sequence[:step]:
                    valid = np.any(abs(candidates-xy[other]) >= half[k]+half[other]+2, axis=1)
                    candidates = candidates[valid]
                if not len(candidates):
                    raise ValueError(f"No legal footprint for family {i}, position {j}")
                xy[k] = candidates[rng.integers(len(candidates))]
            family = f"F{i+1:02d}"
            rows.append(dict(layout_id=f"{family}_L{j+1}", family_id=family, split=SPLITS[i],
                             geometry_mm=[length, width, height], xy_mm=xy.tolist()))
    return rows


def parameters(row):
    length, width, height = row["geometry_mm"]
    packages = [replace(pkg, grid=tuple(np.asarray(xy)/PITCH))
                for pkg, xy in zip(PACKAGES, row["xy_mm"])]
    return dict(packages=packages, height=height, screw_centers=centers(length, width),
                inner_axes=(axis(length), axis(width)))
