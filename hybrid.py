"""Fixed-interface Craig–Bampton and nodal Legendre–Ritz for the covered ECU."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import meshio
import numpy as np
from scipy import linalg, sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from fem import assemble
from model import mesh


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "results_lid"
OUT = ROOT / "results_hybrid"
COUNT = 20
EXTRA = 8


def dofs(nodes):
    return (3 * nodes[:, None] + np.arange(3)).ravel()


def symmetric(a):
    return (a + a.T) * .5


def pcb_basis(points, degree):
    """Total in-plane degree <= degree, thickness orders 0, 1, 2, nested by degree."""
    x, y, z = points.T
    leg = np.polynomial.legendre.legvander
    px, py, pz = leg(x / .065, degree), leg(y / .065, degree), leg((z-.0125)/.0005, 2)
    scalar = np.column_stack([px[:, i] * py[:, d-i] * pz[:, k]
                              for d in range(degree+1) for i in range(d+1) for k in range(3)])
    return np.kron(scalar, np.eye(3))


def cb_basis(K, M, interior, boundary, count):
    kii, mii = (a[interior][:, interior].tocsc() for a in (K, M))
    kib = K[interior][:, boundary].tocsc()
    lu = splu(kii, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
              options={"SymmetricMode": True})
    psi = np.empty(kib.shape, order="F")
    for start in range(0, len(boundary), 16):
        block = slice(start, start+16)
        psi[:, block] = lu.solve(-kib[:, block].toarray())
    inverse = LinearOperator(kii.shape, matvec=lu.solve, dtype=float)
    lam, phi = eigsh(kii, k=count, M=mii, sigma=0., OPinv=inverse, which="LM",
                     tol=1e-10, v0=np.random.default_rng(7).normal(size=len(interior)))
    if not np.all(lam > 0):
        raise ValueError("CB interior has a nonpositive eigenvalue")
    np.testing.assert_allclose(phi.T @ (mii @ phi), np.eye(count), atol=1e-7)
    for start in range(0, len(boundary), 16):
        block = slice(start, start+16)
        rhs = kib[:, block].toarray()
        if np.linalg.norm(kii @ psi[:, block] + rhs) > 1e-7 * np.linalg.norm(rhs):
            raise ArithmeticError("CB static constraint residual too large")
    return psi, phi, lam


def project(A, b, p, h, P, psi, phi, lam=None):
    """Assemble T.T A T without materializing the full dense transformation."""
    bb = A[b][:, b].toarray()
    bp = A[b][:, p] @ P
    pp = P.T @ (A[p][:, p] @ P)
    bh = A[b][:, h]
    bb += bh @ psi
    if lam is not None:
        # Static equilibrium eliminates the stiffness cross term exactly.
        br = np.zeros((len(b), len(lam)))
        rr = np.diag(lam)
    else:
        hh = A[h][:, h]
        for start in range(0, len(b), 32):
            block = slice(start, start+32)
            bb[:, block] += psi.T @ (hh @ psi[:, block] + bh[block].T.toarray())
        mphi = hh @ phi
        br = bh @ phi + psi.T @ mphi
        rr = phi.T @ mphi
    zeros = np.zeros((P.shape[1], phi.shape[1]))
    return np.block([[symmetric(bb), bp, br], [bp.T, symmetric(pp), zeros],
                     [br.T, zeros.T, symmetric(rr)]])


@dataclass
class Basis:
    b: np.ndarray
    p: np.ndarray
    h: np.ndarray
    P: np.ndarray
    psi: np.ndarray
    phi: np.ndarray
    lam: np.ndarray

    def solve(self, kr, mr, degree, count):
        nb = len(self.b)
        npoly = 9 * (degree+1) * (degree+2) // 2
        offset = nb + self.P.shape[1]
        if npoly > self.P.shape[1] or count > len(self.lam):
            raise ValueError("Requested order exceeds precomputed basis")
        idx = np.r_[0:nb+npoly, offset:offset+count]
        k, m = (a[np.ix_(idx, idx)] for a in (kr, mr))
        # Diagonal scaling and inverse spectrum avoid subtracting large high-frequency roots.
        scale = 1 / np.sqrt(k.diagonal())
        k *= scale[:, None] * scale
        m *= scale[:, None] * scale
        invlam, q = linalg.eigh(m, k, subset_by_index=(len(idx)-COUNT-EXTRA, len(idx)-1))
        if not np.all(invlam > 0):
            raise ArithmeticError("Invalid reduced spectrum")
        q = scale[:, None] * q[:, ::-1] / np.sqrt(invlam[::-1])
        u = np.zeros((len(self.b)+len(self.p)+len(self.h), q.shape[1]))
        u[:nb] = q[:nb]
        u[nb:nb+len(self.p)] = self.P[:, :npoly] @ q[nb:nb+npoly]
        u[nb+len(self.p):] = self.psi @ q[:nb] + self.phi[:, :count] @ q[nb+npoly:]
        return 1 / (2*np.pi*np.sqrt(invlam[::-1])), u, len(idx)


def match(ref_hz, hz, cross):
    """One-to-one matching followed by orthogonal alignment only within repeated roots."""
    mac = cross**2
    rows, indices = linear_sum_assignment(-mac)
    np.testing.assert_array_equal(rows, np.arange(len(ref_hz)))
    rotation = np.eye(len(ref_hz))
    subspace = np.empty(len(ref_hz))
    for group in np.split(rows, np.flatnonzero(np.diff(ref_hz) > 1e-5 * ref_hz[:-1]) + 1):
        selected = indices[group]
        block = cross[np.ix_(group, selected)]
        left, singular, right = linalg.svd(block)
        subspace[group] = singular.min()**2
        if len(group) == 1 or np.ptp(hz[selected]) < 1e-5 * hz[selected].mean():
            rotation[np.ix_(group, group)] = right.T @ left.T
        else:
            rotation[group, group] = np.where(np.diag(block) < 0, -1., 1.)
    return indices, rotation, subspace


def main():
    start = perf_counter()
    points, cells, parts, fixed = mesh(21, 2, lid=True)
    center = points[cells[:, :8]].mean(axis=1)
    core = (parts == 2) & ~np.all(np.abs(center[:, :2]) > .055, axis=1)
    pcb, housing = np.unique(cells[core]), np.unique(cells[~core])
    shared = np.intersect1d(pcb, housing)
    nodes = np.setdiff1d(pcb, shared)
    b, p, h = dofs(shared), dofs(nodes), dofs(np.setdiff1d(housing, np.union1d(shared, fixed)))
    order = np.r_[b, p, h]
    np.testing.assert_array_equal(np.sort(order), np.setdiff1d(np.arange(3*len(points)), dofs(fixed)))
    K, M, _ = assemble(points, cells, parts)
    assert K[p][:, h].nnz == M[p][:, h].nnz == 0
    levels = [(8, 24), (12, 24), (16, 24), (16, 48), (20, 48)]
    print("Free, interface, PCB, CB interior:", len(order), len(b), len(p), len(h), flush=True)
    P = pcb_basis(points[nodes], max(d for d, _ in levels))
    psi, phi, lam = cb_basis(K, M, h, b, max(r for _, r in levels))
    basis = Basis(b, p, h, P, psi, phi, lam)
    kr = project(K, b, p, h, P, psi, phi, lam)
    mr = project(M, b, p, h, P, psi, phi)
    offline = perf_counter()-start
    print(f"Offline {offline:.2f}s", flush=True)
    reference = meshio.read(REFERENCE / "assembly.vtu")
    np.testing.assert_array_equal(reference.points, points)
    np.testing.assert_array_equal(reference.cells_dict["hexahedron20"], cells)
    np.testing.assert_array_equal(reference.cell_data_dict["part"]["hexahedron20"], parts)
    ref_hz = np.loadtxt(REFERENCE / "frequencies.csv", skiprows=1, delimiter=",")[:, 1]
    ref = np.column_stack([reference.point_data[f"mode_{j:02d}"].ravel() for j in range(1, COUNT+1)])
    np.testing.assert_allclose(ref.T @ (M @ ref), np.eye(COUNT), atol=1e-7)
    runs, spectra = [], []
    for degree, count in levels:
        tick = perf_counter()
        hz, solution, size = basis.solve(kr, mr, degree, count)
        elapsed = perf_counter()-tick
        U = np.zeros((3*len(points), len(hz)))
        U[order] = solution
        mu = M @ U
        np.testing.assert_allclose(U.T @ mu, np.eye(len(hz)), atol=1e-5)
        # Check elastic energies independently in the original assembled FE space.
        omega = 2*np.pi*hz
        np.testing.assert_allclose((U.T @ (K @ U)) / np.outer(omega, omega),
                                   np.eye(len(hz)), atol=2e-5)
        if spectra and np.any(hz > spectra[-1] * (1+1e-6)):
            raise ArithmeticError("Nested Ritz frequencies increased")
        spectra.append(hz)
        cross = ref.T @ mu
        idx, rotation, similarity = match(ref_hz, hz, cross)
        error = 100 * (hz[idx]/ref_hz - 1)
        runs.append([degree, count, size, np.sqrt(lam[count-1])/(2*np.pi), elapsed,
                     abs(error).mean(), abs(error).max(), similarity.min()])
        print("P, r, DOF, cutoff Hz, seconds, mean/max %, min subspace MAC:", runs[-1], flush=True)
    print("Matched ranks", idx+1, "\nHz", hz[idx], "\nerrors %", error, flush=True)
    OUT.mkdir(exist_ok=True)
    np.savetxt(OUT/"sizes.csv", [[len(order), len(b), len(p), len(h), offline]],
               header="free,interface,PCB_interior,CB_interior,offline_s", delimiter=",",
               comments="", fmt=["%d"]*4 + ["%.4f"])
    aligned = U[:, idx] @ rotation
    aligned_mac = (cross[:, idx] @ rotation)**2
    raw = {f"mode_{j+1:02d}": U[:, j].reshape(-1, 3) for j in range(len(hz))}
    display = {f"aligned_{j+1:02d}": aligned[:, j].reshape(-1, 3) for j in range(COUNT)}
    meshio.write_points_cells(OUT/"assembly.vtu", points, [("hexahedron20", cells)],
                              point_data={**raw, **display, "fixed": reference.point_data["fixed"]},
                              cell_data={"part": [parts]})
    np.savetxt(OUT/"frequencies.csv", np.c_[np.arange(1,len(hz)+1), hz], delimiter=",",
               header="mode,frequency_Hz", comments="", fmt=["%d","%.8f"])
    np.savetxt(OUT/"comparison.csv", np.c_[np.arange(1,COUNT+1),idx+1,ref_hz,hz[idx],error,
               cross[np.arange(COUNT),idx]**2, aligned_mac.diagonal(), similarity], delimiter=",",
               header="FEM_mode,ROM_mode,FEM_Hz,ROM_Hz,error_pct,raw_MAC,aligned_MAC,min_cos2",
               comments="", fmt=["%d","%d"]+["%.9f"]*6)
    np.savetxt(OUT/"convergence.csv", runs, delimiter=",", comments="",
               header="degree,CB_modes,DOFs,cutoff_Hz,solve_reconstruct_s,mean_abs_pct,max_abs_pct,min_cos2")
    np.savetxt(OUT/"mac.csv", cross**2, delimiter=",")
    np.savetxt(OUT/"aligned_mac.csv", aligned_mac, delimiter=",")


if __name__ == "__main__":
    main()
