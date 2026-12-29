"""Two independent Craig–Bampton bodies coupled only by four 6-DOF joints."""
import argparse
from pathlib import Path

import meshio
import numpy as np
from scipy import linalg, sparse

from fem import assemble, modes
from hybrid import cb_basis, dofs, match, symmetric
from model import mesh


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_joints"
CENTERS = np.array([[-60, -60, 12], [60, -60, 12], [60, 60, 12], [-60, 60, 12]]) * .001
PORT = np.arange(24)
INTERNAL = 48


def rigid_map(points, centers):
    """u(x) = t + theta cross (x - center), with rotations in radians."""
    delta = points[:, None, :] - centers[None, :, :]
    owner = np.linalg.norm(delta, axis=2).argmin(axis=1)
    arm = delta[np.arange(len(points)), owner]
    if np.any(np.linalg.norm(arm, axis=1) > .006):
        raise ValueError("Contact node outside the screw neighborhood")
    block = np.zeros((len(points), 3, 6))
    block[:, :, :3] = np.eye(3)
    block[:, :, 3:] = np.cross(np.eye(3)[None, :, :], arm[:, None, :]).transpose(0, 2, 1)
    rows = np.arange(3 * len(points)).reshape(-1, 3, 1)
    cols = owner[:, None, None] * 6 + np.arange(6)
    rows, cols = np.broadcast_arrays(rows, cols)
    mapping = sparse.csr_matrix((block.ravel(), (rows.ravel(), cols.ravel())),
                                shape=(3 * len(points), 6 * len(centers)))
    mapping.eliminate_zeros()
    return mapping, owner


def screw_inertia(points, cells, centers=CENTERS):
    # Split at the common reference plane. Neither half contributes elastic stiffness.
    result = []
    for upper in (True, False):
        selected = cells[(points[cells[:, :8], 2].mean(axis=1) > .012) == upper]
        nodes, local = np.unique(selected.ravel(), return_inverse=True)
        _, mass, _ = assemble(points[nodes], local.reshape(-1, 20), np.full(len(selected), 3))
        rigid, _ = rigid_map(points[nodes], centers)
        result.append((rigid.T @ mass @ rigid).toarray())
    return result


def body(points, cells, parts, contact, fixed, inertia):
    boundary = np.flatnonzero(contact)
    interior = np.setdiff1d(np.flatnonzero(~contact), fixed)
    rigid, owner = rigid_map(points[boundary], CENTERS)
    labels = np.zeros(len(points), dtype=int)
    labels[boundary] = owner + 1
    rows = np.r_[dofs(boundary), dofs(interior)]
    expand = sparse.block_diag((rigid, sparse.eye(3*len(interior))), format="coo")
    expand = sparse.csr_matrix((expand.data, (rows[expand.row], expand.col)),
                               shape=(3*len(points), expand.shape[1]))
    K, M, _ = assemble(points, cells, parts)
    k, m = [(expand.T @ a @ expand).tocsr() for a in (K, M)]
    m += sparse.block_diag((inertia, sparse.csr_matrix((3*len(interior),)*2)), format="csr")
    psi, phi, _ = cb_basis(k, m, np.arange(24, k.shape[0]), PORT, INTERNAL)
    T = np.vstack([np.eye(24, 24+INTERNAL), np.column_stack([psi, phi])])
    return k, m, T, expand, labels


def joint_matrix(k, size, housing_start):
    k = np.asarray(k, dtype=float)
    if k.shape != (4, 6) or not np.all(np.isfinite(k) & (k >= 0)):
        raise ValueError("Expected four finite nonnegative rows: kx,ky,kz,krx,kry,krz")
    J = sparse.csr_matrix((np.r_[np.ones(24), -np.ones(24)],
                           (np.tile(PORT, 2), np.r_[PORT, housing_start + PORT])), shape=(24, size))
    return J.T @ sparse.diags(k.ravel()) @ J


def build():
    points, cells, parts, fixed = mesh(21, 2, lid=True)
    inertia = screw_inertia(points, cells[parts == 3])
    bodies, xyz, elements, tags, labels = [], [], [], [], []
    for side, mask in enumerate((parts == 2, np.isin(parts, [1, 4]))):
        nodes, local = np.unique(cells[mask].ravel(), return_inverse=True)
        local = local.reshape(-1, 20)
        # Find contacts on the original mesh, then renumber each body independently.
        contact = np.isin(nodes, np.unique(cells[~mask]))
        frozen = np.flatnonzero(np.isin(nodes, fixed))
        k, m, T, expand, port = body(points[nodes], local, parts[mask], contact, frozen, inertia[side])
        bodies.append((k, m, T, expand))
        elements.append(local + sum(map(len, xyz)))
        xyz.append(points[nodes])
        tags.append(parts[mask])
        labels.append(port)
    K, M, T, expand = [sparse.block_diag(pair, format="csr") for pair in zip(*bodies)]
    return (K, M, T, expand, bodies[0][0].shape[0], np.vstack(xyz),
            np.vstack(elements), np.concatenate(tags), np.concatenate(labels))


def solve_reduced(K0, M, stiffness):
    K = K0 + joint_matrix(stiffness, len(K0), len(K0)//2).toarray()
    lam, vectors = linalg.eigh(symmetric(K), M, subset_by_index=(0, 19))
    if not np.all(lam > 0):
        raise ValueError("Nonpositive eigenvalue: check for an unsupported PCB motion")
    return np.sqrt(lam)/(2*np.pi), vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stiffness", type=Path, default=ROOT / "joint_stiffness.csv")
    parser.add_argument("--rebuild", action="store_true", help="build both CB bases and validate against full FEM")
    args = parser.parse_args()
    stiffness = np.loadtxt(args.stiffness, delimiter=",", skiprows=1)
    path = OUT / "basis.npz"
    if args.rebuild:
        K, M, T, expand, split, points, cells, parts, port = build()
        K0, Mr = [symmetric((T.T @ A @ T).toarray()) for A in (K, M)]
        lift = (expand @ T).toarray()
        print("Uncoupled full / reduced DOFs:", K.shape[0], len(K0), flush=True)
        np.testing.assert_array_equal(K0[:72, 72:], 0)
        np.testing.assert_array_equal(Mr[:72, 72:], 0)
    else:
        if not path.exists():
            parser.error("First run with --rebuild to generate the stiffness-independent basis")
        with np.load(path) as cache:
            K0, Mr, lift, points, cells, parts, port = [cache[key] for key in
                                                      ("K0", "M", "lift", "points", "cells", "parts", "port")]
    hz, vectors = solve_reduced(K0, Mr, stiffness)
    OUT.mkdir(exist_ok=True)
    if args.rebuild:
        full, U, _ = modes(K + joint_matrix(stiffness, K.shape[0], split), M, np.array([], dtype=int),
                           count=24)
        overlap = vectors.T @ (T.T @ (M @ U.reshape(K.shape[0], -1)))
        idx, _, score = match(hz, full, overlap)
        error = 100 * (hz/full[idx] - 1)
        print("Max abs error (%), min cos²:", abs(error).max(), score.min())
        np.savetxt(OUT/"validation.csv", np.c_[np.arange(1,21),idx+1,hz,full[idx],error,score],
                   header="CB_mode,FEM_mode,CB_Hz,FEM_Hz,error_pct,min_cos2", comments="", delimiter=",")
        np.savetxt(OUT/"validation_stiffness.csv", stiffness, delimiter=",")
        np.savez_compressed(path, K0=K0, M=Mr, lift=lift, points=points, cells=cells, parts=parts, port=port)
    u = (lift @ vectors).reshape(-1, 3, 20)
    fields = {f"mode_{i+1:02d}": u[:, :, i] for i in range(20)}
    meshio.write_points_cells(OUT/"assembly.vtu", points, [("hexahedron20", cells)],
                              point_data={**fields, "port": port}, cell_data={"part": [parts]})
    np.savetxt(OUT/"frequencies.csv", np.c_[np.arange(1,21),hz], delimiter=",",
               header="mode,frequency_Hz", comments="", fmt=["%d","%.8f"])
    np.savetxt(OUT/"stiffness.csv", stiffness, delimiter=",")
    print("Hz:", hz.round(4))


if __name__ == "__main__":
    main()
