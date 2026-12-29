"""Covered ECU: same seven solids and elastic joints in full FEM and CB."""
from dataclasses import dataclass

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import meshio
import numpy as np
from scipy import linalg, sparse
from skfem import Basis, ElementHexS2, ElementVector, MeshHex, asm
from skfem.models.elasticity import lame_parameters, linear_elasticity
from skfem.models.poisson import mass
from skfem.quadrature import get_quadrature

from fem import assemble, modes
from hybrid import ROOT, cb_basis, dofs, match, symmetric
from joints import CENTERS, rigid_map, screw_inertia
from model import REFERENCE, mesh


OUT = ROOT / "results_populated"
PITCH = 110 / 21
GAP = .15


@dataclass(frozen=True)
class Package:
    name: str
    grid: tuple
    size: tuple
    density: float
    young_gpa: float
    poisson: float
    stiffness: tuple

    @property
    def center(self):
        return np.array([*(np.array(self.grid) * PITCH), 13 + GAP]) * .001

    @property
    def ports(self):
        offsets = [(-1, 0), (1, 0)] if self.name != "U1" else [
            (-1, -1), (1, -1), (1, 1), (-1, 1)]
        return self.center + np.array([[x*PITCH, y*PITCH, -GAP/2]
                                       for x, y in offsets]) * .001


CAP = ((14, 7, 4), 2200, 5, .32, (2e7, 2e7, 5e7, 30, 30, 20))
COIL = ((16, 14, 6), 4400, 20, .28, (5e7, 5e7, 1e8, 80, 80, 50))
CHIP = ((18, 18, 1.6), 2300, 18, .28, (1e7, 1e7, 3e7, 10, 10, 8))
PACKAGES = [Package("C1", (-6.5, 5.5), *CAP), Package("C2", (5.5, -6.5), *CAP),
            Package("L1", (-3.5, -3.5), *COIL), Package("L2", (6.5, 4.5), *COIL),
            Package("U1", (.5, 1.5), *CHIP)]


def hex_rule():
    """Use scikit-fem on [0,1]^3 in the project's VTK node ordering."""
    element = ElementHexS2()
    order = [np.flatnonzero((element.doflocs == x).all(axis=1)).item()
             for x in (REFERENCE + 1) / 2]
    X, weights = get_quadrature(element, 5)
    data = [element.lbasis(X, i) for i in order]
    values = np.array([v for v, _ in data])
    gradients = np.array([g for _, g in data])
    return [(values[:, j], gradients[:, :, j], w) for j, w in enumerate(weights)]


def package_solid(pkg):
    lengths = np.array(pkg.size) * .001
    axes = [np.linspace(-a/2, a/2, 7) for a in lengths[:2]]
    solid = MeshHex.init_tensor(*axes, np.linspace(0, lengths[2], 3))
    scalar = Basis(solid, ElementHexS2(), intorder=5)
    basis = Basis(solid, ElementVector(ElementHexS2()), intorder=5)
    points = scalar.doflocs.T + pkg.center
    # Map structured physical axes to VTK's corner and edge order.
    corners = points[scalar.element_dofs[:, 0]]
    loc = 2 * (corners - corners.min(0)) / np.ptp(corners, axis=0) - 1
    order = [np.argmin(np.linalg.norm(loc - ref, axis=1)) for ref in REFERENCE]
    np.testing.assert_allclose(loc[order], REFERENCE, atol=1e-12)
    cells = scalar.element_dofs[order].T
    lam, mu = lame_parameters(pkg.young_gpa * 1e9, pkg.poisson)
    K = asm(linear_elasticity(lam, mu), basis)
    M = sparse.kron(pkg.density * asm(mass, scalar), sparse.eye(3), format="csr")
    np.testing.assert_allclose(M.sum()/3, lengths.prod()*pkg.density, rtol=1e-10)
    return points, cells, K, M


def pads(points, ports, z):
    face = np.isclose(points[:, 2], z, rtol=0, atol=1e-10)
    return [np.flatnonzero(face & (np.linalg.norm(points[:, :2]-c[:2], axis=1) <= .00265))
            for c in ports]


def constrain(points, K, M, fixed, centers, groups, inertia=None):
    """Independent, colocated six-coordinate patches followed by free nodal DOFs."""
    boundary = np.concatenate(groups)
    if len(np.unique(np.r_[boundary, fixed])) != len(boundary) + len(fixed):
        raise ValueError("Overlapping ports or fixed nodes")
    interior = np.setdiff1d(np.arange(len(points)), np.r_[boundary, fixed])
    blocks = []
    for c, nodes in zip(centers, groups):
        R, _ = rigid_map(points[nodes], c[None, :])
        if np.linalg.matrix_rank(R.toarray()) != 6:
            raise ValueError(f"Degenerate port at {c}")
        blocks.append(R)
    rows = dofs(np.r_[boundary, interior])
    E = sparse.block_diag([*blocks, sparse.eye(3*len(interior))], format="coo")
    E = sparse.csr_matrix((E.data, (rows[E.row], E.col)), (len(points)*3, E.shape[1]))
    k, m = [(E.T @ A @ E).tocsr() for A in (K, M)]
    if inertia is not None:
        m += sparse.block_diag([inertia, sparse.csr_matrix((m.shape[0]-len(inertia),)*2)])
    return k, m, E, 6*len(centers)


def build(*, packages=PACKAGES, screw_centers=CENTERS, inner_axes=None, height=22):
    p, c, tags, fixed = mesh(21, 2, lid=True, inner_axes=inner_axes, rim=height-2)
    inertia = screw_inertia(p, c[tags == 3], screw_centers)
    ports = np.vstack([pkg.ports for pkg in packages])
    bodies, geometry = [], []
    rule = hex_rule()
    for side, mask in enumerate((tags == 2, np.isin(tags, [1, 4]))):
        ids, indices = np.unique(c[mask], return_inverse=True)
        points, cells = p[ids], indices.reshape(-1, 20)
        K, M, _ = assemble(points, cells, tags[mask], rule=rule)
        contact = np.flatnonzero(np.isin(ids, np.unique(c[~mask])))
        _, owner = rigid_map(points[contact], screw_centers)
        groups = [contact[owner == i] for i in range(4)]
        centers = screw_centers
        if side == 0:
            centers = np.vstack([centers, ports])
            groups.extend(pads(points, ports, .013))
        bodies.append(constrain(points, K, M, np.flatnonzero(np.isin(ids, fixed)),
                                centers, groups, inertia[side]))
        geometry.append((points, cells, tags[mask]))
    for tag, pkg in enumerate(packages, 5):
        points, cells, K, M = package_solid(pkg)
        bodies.append(constrain(points, K, M, np.array([], int), pkg.ports,
                                pads(points, pkg.ports, pkg.center[2])))
        geometry.append((points, cells, np.full(len(cells), tag)))
    return bodies, geometry


def couple(bodies, packages=PACKAGES):
    K, M = [sparse.block_diag([b[i] for b in bodies], format="csr") for i in (0, 1)]
    offsets = np.cumsum([b[0].shape[0] for b in bodies])
    # PCB port order is exactly the concatenation of all counterpart ports.
    other = np.concatenate([start + np.arange(b[3]) for start, b in zip(offsets, bodies[1:])])
    screws = np.loadtxt(ROOT/"joint_stiffness.csv", delimiter=",", skiprows=1)
    k = np.concatenate([screws.ravel(), *[np.tile(pkg.stiffness, len(pkg.ports))
                                          for pkg in packages]])
    n = bodies[0][3]
    if len(other) != n or len(k) != n or not np.all(np.isfinite(k) & (k > 0)):
        raise ValueError("Inconsistent joint parameters")
    J = sparse.csr_matrix((np.repeat([1., -1.], n), (np.tile(np.arange(n), 2),
                           np.r_[np.arange(n), other])), shape=(n, K.shape[0]))
    return K + J.T @ sparse.diags(k) @ J, M


def write(case, geometry, hz, u):
    folder = OUT / case
    folder.mkdir(parents=True, exist_ok=True)
    offsets = np.cumsum([0] + [len(p) for p, _, _ in geometry])
    cells = np.vstack([c + start for start, (_, c, _) in zip(offsets, geometry)])
    fields = {f"mode_{i+1:02d}": v.reshape(-1, 3) for i, v in enumerate(u.T)}
    meshio.write_points_cells(folder/"assembly.vtu", np.vstack([g[0] for g in geometry]),
                              [("hexahedron20", cells)], point_data=fields,
                              cell_data={"part": [np.concatenate([g[2] for g in geometry])]})
    np.savetxt(folder/"frequencies.csv", np.c_[np.arange(1, 21), hz], delimiter=",",
               header="mode,frequency_Hz", comments="", fmt=["%d", "%.9f"])


def overview(error, score):
    fig = Figure(figsize=(11, 5), layout="constrained")
    layout, metrics = fig.subfigures(1, 2)
    ax = layout.subplots()
    ax.set(xlim=(-65, 65), ylim=(-65, 65), aspect="equal",
           xlabel="X (mm)", ylabel="Y (mm)", title="PCB top view | lid hidden")
    ax.set_facecolor("#e4f4ee")
    ax.scatter(*CENTERS[:, :2].T*1000, s=65, color="#536378")
    for pkg, color in zip(PACKAGES, ["#2176a1"]*2 + ["#bd5418"]*2 + ["#493d75"]):
        x, y = pkg.center[:2]*1000
        w, h, _ = pkg.size
        ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, color=color))
        ax.text(x, y, pkg.name, ha="center", va="center", color="white", weight="bold")
    a, b = metrics.subplots(2, 1, sharex=True)
    indices = np.arange(1, 21)
    a.bar(indices, abs(error), color="#2176a1")
    a.set(title="Seven-body CB vs. full FEM", ylabel="Frequency error (%)")
    b.bar(indices, 1-score, color="#bd5418")
    b.set(xticks=indices, xlabel="Matched FEM mode", ylabel="1 - min cos²")
    fig.savefig(OUT/"overview.png", dpi=160)


def main():
    bodies, geometry = build()
    K, M = couple(bodies)
    E = sparse.block_diag([b[2] for b in bodies], format="csr")
    print("Full DOFs:", K.shape[0], flush=True)
    hz, u, residual = modes(K, M, np.array([], int))
    U = u.reshape(-1, 20)
    write("fem", geometry, hz, E @ U)
    print("FEM Hz:", hz, flush=True)
    bases = []
    for (k, m, _, n), count in zip(bodies, [64, 48, 8, 8, 8, 8, 8]):
        psi, phi, _ = cb_basis(k, m, np.arange(n, k.shape[0]), np.arange(n), count)
        bases.append(np.vstack([np.eye(n, n+count), np.column_stack([psi, phi])]))
    T = sparse.block_diag(bases, format="csr")
    kr, mr = [symmetric((T.T @ (A @ T)).toarray()) for A in (K, M)]
    lam, v = linalg.eigh(kr, mr, subset_by_index=(0, 27))
    if not np.all(lam > 0):
        raise ValueError("Nonpositive reduced eigenvalues")
    freq = np.sqrt(lam)/(2*np.pi)
    V = T @ v
    np.testing.assert_allclose(V.T @ (M @ V), np.eye(28), atol=1e-7)
    cross = U.T @ (M @ V)
    idx, rot, score = match(hz, freq, cross)
    error = 100*(freq[idx]/hz-1)
    write("cb", geometry, freq[idx], E @ (V[:, idx] @ rot))
    np.savetxt(OUT/"comparison.csv", np.c_[np.arange(1,21), idx+1, hz, freq[idx], error,
               cross[np.arange(20), idx]**2, score, residual], delimiter=",", comments="",
               header="FEM_mode,CB_mode,FEM_Hz,CB_Hz,error_pct,MAC,min_cos2,FEM_residual")
    overview(error, score)
    print("CB DOFs, mean/max error (%), min cos²:", len(kr), abs(error).mean(),
          abs(error).max(), score.min())


if __name__ == "__main__":
    main()
