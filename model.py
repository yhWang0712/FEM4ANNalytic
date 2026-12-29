"""Conforming 20-node solid mesh. Geometry in mm until final conversion to SI."""
from itertools import product

import numpy as np


def isotropic(E, nu):
    shear = E / (2 * (1 + nu))
    C = np.diag([2 * shear] * 3 + [shear] * 3)
    C[:3, :3] += E * nu / ((1 + nu) * (1 - 2 * nu))
    return C


def pcb_stiffness():
    ex, ey, ez = 32.81e9, 32.81e9, 9.3e9
    s = np.diag([1 / ex, 1 / ey, 1 / ez, 1 / 11.372e9, 1 / 4.9569e9, 1 / 4.9569e9])
    s[0, 1] = s[1, 0] = -0.14 / ex
    s[0, 2] = s[2, 0] = -0.29 / ex
    s[1, 2] = s[2, 1] = -0.29 / ey
    return np.linalg.inv(s)


# Voigt order: xx, yy, zz, engineering xy, yz, xz.
MATERIALS = {
    1: ("Al housing", 2700., isotropic(69e9, 0.33)),
    2: ("PCB", 2920., pcb_stiffness()),
    3: ("Steel screws", 7850., isotropic(210e9, 0.30)),
    4: ("Al lid", 2700., isotropic(69e9, 0.33)),
}
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]
VERTICES = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                     [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
REFERENCE = np.vstack([VERTICES, [(VERTICES[i] + VERTICES[j]) / 2 for i, j in EDGES]])


def patches(divisions, *, inner_axes=None):
    """Return planar Q8 patches and region tags, with circular mid-edge nodes."""
    if inner_axes is None:
        inner_axes = (np.linspace(-55, 55, divisions + 1),) * 2
    hx, hy = (axis[-1] + 10 for axis in inner_axes)
    ax, ay = [np.r_[a[0]-np.array([20, 18, 10, 5]), a, a[-1]+np.array([5, 10, 18, 20])]
              for a in inner_axes]
    for i, j in product(range(len(ax) - 1), range(len(ay) - 1)):
        x, X = ax[i:i+2]
        y, Y = ay[j:j+2]
        a, b = abs((x + X) / 2), abs((y + Y) / 2)
        if hx-10 < a < hx and hy-10 < b < hy:
            continue
        corners = np.array([[x, y], [X, y], [X, Y], [x, Y]])
        mids = (corners + np.roll(corners, -1, axis=0)) / 2
        region = "wall" if a > hx+8 or b > hy+8 else "plate" if a < hx and b < hy else "base"
        yield np.vstack([corners, mids]), region

    def radial(index, radius):
        angle = index * np.pi / 4
        direction = np.array([np.cos(angle), np.sin(angle)])
        if radius in (0.7, 5):
            return radius * direction / np.abs(direction).max()
        return radius * direction

    for center in product((5-hx, hx-5), (5-hy, hy-5)):
        for i in range(0, 8, 2):
            a, b, c = [radial(i + k, 0.7) for k in range(3)]
            yield np.array([[0, 0], a, b, c, a / 2, (a+b)/2, (b+c)/2, c / 2]) + center, "shaft"
        for inner, outer, tag in [(0.7, 1.5, "shaft"), (1.5, 3, "head"),
                                  (3, 4, "boss"), (4, 5, "plate")]:
            for i in range(8):
                a, b = radial(i, inner), radial(i, outer)
                c, d = radial(i + 1, outer), radial(i + 1, inner)
                yield np.array([a, b, c, d, (a + b) / 2,
                                radial(i + 0.5, outer) if outer != 5 else (b + c) / 2,
                                (c + d) / 2, radial(i + 0.5, inner) if inner != 0.7
                                else (d + a) / 2]) + center, tag


def mesh(divisions, layers, *, lid=False, inner_axes=None, rim=20):
    ids, cells, parts, fixed = {}, [], [], set()
    for patch, tag in patches(divisions, inner_axes=inner_axes):
        on_mount = tag in ("shaft", "head", "boss")
        spans = [(0, 3, 1, layers)]
        if tag == "wall":
            spans.append((3, rim, 1, round((rim-3)/4.25)))
        if on_mount:
            spans.extend([(3, 8, 1, 1), (8, 12, 3 if tag == "shaft" else 1, 1)])
        if tag not in ("wall", "base"):
            spans.append((12, 13, 3 if tag == "shaft" else 2, layers))
        if tag in ("shaft", "head"):
            spans.append((13, 15, 3, 1))
        if lid:
            spans.append((rim, rim+2, 4, layers))
        for bottom, top, part, count in spans:
            levels = np.linspace(bottom, top, count + 1)
            for lo, hi in zip(levels, levels[1:]):
                xy = np.vstack([patch[:4], patch[:4], patch[4:], patch[4:], patch[:4]])
                z = (lo + hi + REFERENCE[:, 2] * (hi - lo)) / 2
                nodes = [ids.setdefault(tuple(p), len(ids)) for p in np.c_[xy, z].round(9)]
                if lo == 0 and on_mount:
                    fixed.update(nodes[:4] + nodes[8:12])
                cells.append(nodes)
                parts.append(part)
    return (np.array(list(ids)) * 1e-3, np.array(cells), np.array(parts),
            np.array(sorted(fixed)))
