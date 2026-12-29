"""Full 3-D small-strain Hex20 elasticity, consistent mass, SI units (FEniCSx + SLEPc/MUMPS)."""
from functools import lru_cache
from itertools import product
import os

for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("OMP_DYNAMIC", "FALSE")

import basix
import basix.ufl
from dolfinx import fem as dfem, mesh as dmesh
from dolfinx.fem.petsc import assemble_matrix
from mpi4py import MPI
import numpy as np
from petsc4py import PETSc
from scipy import sparse
from slepc4py import SLEPc
import ufl

from model import MATERIALS, REFERENCE, VERTICES


def shape(x):
    factors = 1 + REFERENCE * x
    n = factors.prod(axis=1) / 8
    dn = np.empty((20, 3))
    for j in range(3):
        dn[:, j] = REFERENCE[:, j] * factors[:, (j + 1) % 3] * factors[:, (j + 2) % 3] / 8
    linear = VERTICES @ x - 2
    dn[:8] = dn[:8] * linear[:, None] + n[:8, None] * VERTICES
    n[:8] *= linear
    for j in range(3):
        edge = REFERENCE[:, j] == 0
        dn[edge] *= 2 * (1 - x[j] ** 2)
        dn[edge, j] = -4 * x[j] * n[edge]
        n[edge] *= 2 * (1 - x[j] ** 2)
    return n, dn


def quadrature():
    x, w = np.polynomial.legendre.leggauss(3)
    for i in product(range(3), repeat=3):
        yield (*shape(x[list(i)]), w[list(i)].prod())


def element(coords, part, rule):
    _, rho, C = MATERIALS[part]
    k, m = np.zeros((60, 60)), np.zeros((20, 20))
    B = np.zeros((6, 60))
    for n, dn, weight in rule:
        jac = coords.T @ dn
        dv = np.linalg.det(jac) * weight
        if not dv > 0:
            raise ValueError("Nonpositive element Jacobian")
        dx, dy, dz = (dn @ np.linalg.inv(jac)).T
        B[0, 0::3], B[1, 1::3], B[2, 2::3] = dx, dy, dz
        B[3, 0::3], B[3, 1::3] = dy, dx
        B[4, 1::3], B[4, 2::3] = dz, dy
        B[5, 0::3], B[5, 2::3] = dz, dx
        k += (B.T @ C @ B) * dv
        m += np.outer(n, n) * (rho * dv)
    return (k + k.T) / 2, m


@lru_cache(maxsize=1)
def _reference_maps():
    """Precompute exact curved-Hex20 -> Hex27 geometry map and Basix S2 <-> VTK nodal transform."""
    eL2 = basix.ufl.element(
        "Lagrange", "hexahedron", 2, shape=(3,), lagrange_variant=basix.LagrangeVariant.equispaced
    )
    ptsL2 = 2.0 * eL2.basix_element.points - 1.0  # shape (27, 3) in [-1, 1]^3
    hex20_to_l2 = np.array([shape(pt)[0] for pt in ptsL2], dtype=np.float64)

    l2_vtk_cols, vtk_src_cols = [], []
    l2_face_cols, face_corner_groups = [], []
    l2_center_col = None
    for col, pt in enumerate(ptsL2):
        dist = np.linalg.norm(REFERENCE - pt, axis=1)
        if dist.min() < 1e-12:
            l2_vtk_cols.append(col)
            vtk_src_cols.append(int(dist.argmin()))
        elif int(np.sum(np.abs(pt) > 0.5)) == 1:
            l2_face_cols.append(col)
            corners = np.flatnonzero(REFERENCE[:8] @ pt > 0.5)
            if len(corners) != 4:
                raise RuntimeError("Unexpected face corner count for Hex27")
            face_corner_groups.append(corners)
        else:
            if not np.allclose(pt, 0.0, atol=1e-12):
                raise RuntimeError(f"Unexpected Hex27 reference point: {pt}")
            l2_center_col = col
    if len(l2_vtk_cols) != 20 or len(l2_face_cols) != 6 or l2_center_col is None:
        raise RuntimeError("Failed to classify Hex27 reference points")

    # Basix S2 integral-moment DOFs <-> VTK Hex20 nodal DOFs: c_basix = P1 @ u_vtk
    eS = basix.ufl.element("S", "hexahedron", 2)
    tab = eS.basix_element.tabulate(0, (REFERENCE + 1.0) / 2.0)[0, :, :, 0]  # (20, 20)
    P1 = np.linalg.inv(tab)

    corner_basix, corner_vtk = [], []
    edge_specs = []
    for b_idx in range(20):
        nz = np.flatnonzero(np.abs(P1[b_idx]) > 1e-12)
        if len(nz) == 1:
            if not np.isclose(P1[b_idx, nz[0]], 1.0, atol=1e-12):
                raise RuntimeError("Unexpected corner basis weight")
            corner_basix.append(b_idx)
            corner_vtk.append(int(nz[0]))
        elif len(nz) == 3:
            ends = [int(i) for i in nz if i < 8]
            mids = [int(i) for i in nz if i >= 8]
            if len(ends) != 2 or len(mids) != 1:
                raise RuntimeError("Unexpected edge basis support")
            wa, wb, wm = float(P1[b_idx, ends[0]]), float(P1[b_idx, ends[1]]), float(P1[b_idx, mids[0]])
            if not np.isclose(wa, wb, atol=1e-12):
                raise RuntimeError("Edge basis transform is not endpoint-symmetric")
            edge_specs.append((b_idx, ends[0], ends[1], mids[0], wa, wm))
        else:
            raise RuntimeError(f"Unexpected Basix S2 basis transform row size: {len(nz)}")

    if len(corner_basix) != 8 or len(edge_specs) != 12:
        raise RuntimeError("Unexpected corner/edge DOF split in Basix S2")

    return (
        eL2,
        hex20_to_l2,
        np.array(l2_vtk_cols, dtype=np.int64),
        np.array(vtk_src_cols, dtype=np.int64),
        np.array(l2_face_cols, dtype=np.int64),
        np.array(face_corner_groups, dtype=np.int64),
        int(l2_center_col),
        np.array(corner_basix, dtype=np.int64),
        np.array(corner_vtk, dtype=np.int64),
        edge_specs,
    )


def _curved_domain(points, cells):
    """Build an exact curved-Hex27 DOLFINx mesh representing the VTK curved-Hex20 geometry."""
    (
        eL2,
        hex20_to_l2,
        l2_vtk_cols,
        vtk_src_cols,
        l2_face_cols,
        face_corner_groups,
        l2_center_col,
        *_,
    ) = _reference_maps()

    n_nodes = len(points)
    n_cells = len(cells)
    conn27 = np.empty((n_cells, 27), dtype=np.int64)
    conn27[:, l2_vtk_cols] = cells[:, vtk_src_cols]

    # Deduplicate shared quadrilateral faces by their sorted 4 corner node IDs.
    face_keys = np.sort(cells[:, face_corner_groups], axis=2).reshape(-1, 4)
    _, first_idx, inv = np.unique(face_keys, axis=0, return_index=True, return_inverse=True)
    n_faces = len(first_idx)
    conn27[:, l2_face_cols] = n_nodes + inv.reshape(n_cells, 6)

    cell_idx = first_idx // 6
    face_idx = first_idx % 6
    face_weights = hex20_to_l2[l2_face_cols][face_idx]
    face_coords = np.einsum("ij,ijk->ik", face_weights, points[cells[cell_idx]])

    conn27[:, l2_center_col] = n_nodes + n_faces + np.arange(n_cells, dtype=np.int64)
    center_coords = np.einsum("j,ijk->ik", hex20_to_l2[l2_center_col], points[cells])

    coords27 = np.vstack([points, face_coords, center_coords])
    return dmesh.create_mesh(MPI.COMM_SELF, conn27, eL2, coords27)


def _nodal_transform(space, cells, orig, n_points):
    """Sparse exact basis-change matrix C: c_basix = C @ u_vtk_nodal."""
    *_, corner_basix, corner_vtk, edge_specs = _reference_maps()
    dmap = space.dofmap.list
    vtk_cells = cells[orig]

    c_rows = dmap[:, corner_basix].ravel()
    c_cols = vtk_cells[:, corner_vtk].ravel()
    u_rows, first = np.unique(c_rows, return_index=True)
    rows = [u_rows]
    cols = [c_cols[first]]
    vals = [np.ones(len(u_rows), dtype=np.float64)]

    # Edge DOFs are symmetric in their two endpoints: c_e = wa*(u_a + u_b) + wm*u_m.
    e_rows = np.concatenate([dmap[:, b] for b, *_ in edge_specs])
    e_a = np.concatenate([vtk_cells[:, a] for _, a, *_ in edge_specs])
    e_b = np.concatenate([vtk_cells[:, b] for _, _, b, *_ in edge_specs])
    e_m = np.concatenate([vtk_cells[:, m] for _, _, _, m, *_ in edge_specs])
    e_wa = np.concatenate([np.full(len(dmap), wa) for *_, wa, _ in edge_specs])
    e_wm = np.concatenate([np.full(len(dmap), wm) for *_, wm in edge_specs])

    ue_rows, e_first = np.unique(e_rows, return_index=True)
    rows.extend([ue_rows, ue_rows, ue_rows])
    cols.extend([e_a[e_first], e_b[e_first], e_m[e_first]])
    vals.extend([e_wa[e_first], e_wa[e_first], e_wm[e_first]])

    C1 = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(space.dofmap.index_map.size_local, n_points),
    )
    return sparse.kron(C1, sparse.eye(3, format="csr"), format="csr")


def _petsc_to_csr(mat):
    csr = sparse.csr_matrix(mat.getValuesCSR()[::-1], shape=mat.size, copy=True)
    mat.destroy()
    csr.eliminate_zeros()
    return csr


def _strain(field):
    """Voigt engineering strain matching model.MATERIALS order: xx, yy, zz, xy, yz, xz."""
    g = ufl.sym(ufl.grad(field))
    return ufl.as_vector([g[0, 0], g[1, 1], g[2, 2], 2 * g[0, 1], 2 * g[1, 2], 2 * g[0, 2]])


def assemble(points, cells, parts, *, rule=None):
    """Assemble global Hex20 K, M and per-cell masses via FEniCSx (DOLFINx)."""
    points = np.asarray(points, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.int64)
    parts = np.asarray(parts, dtype=np.int32)

    domain = _curved_domain(points, cells)
    orig = domain.topology.original_cell_index
    ordered_parts = parts[orig]
    unique_parts = [int(t) for t in np.unique(ordered_parts)]

    tags = dmesh.meshtags(domain, 3, np.arange(len(cells), dtype=np.int32), ordered_parts)
    dx = ufl.Measure("dx", domain=domain, subdomain_data=tags, metadata={"quadrature_degree": 5})

    dg0 = dfem.functionspace(domain, ("DG", 0))
    w_dg0 = ufl.TestFunction(dg0)
    vol_form = dfem.form(w_dg0 * dx)
    vol_vec = dfem.assemble_vector(vol_form).array
    volumes = np.empty(len(cells), dtype=np.float64)
    volumes[orig] = vol_vec[dg0.dofmap.list[:, 0]]
    if not np.all(volumes > 0):
        raise ValueError("Nonpositive element Jacobian")
    rhos = np.array([MATERIALS[int(p)][1] for p in parts], dtype=np.float64)
    cell_masses = volumes * rhos

    V = dfem.functionspace(domain, ("S", 2, (3,)))
    trial, test = ufl.TrialFunction(V), ufl.TestFunction(V)

    stiffness_terms = []
    mass_terms = []
    for part_id in unique_parts:
        _, rho, C = MATERIALS[part_id]
        C_const = dfem.Constant(domain, np.asarray(C, dtype=np.float64))
        rho_const = dfem.Constant(domain, np.float64(rho))
        stiffness_terms.append(
            ufl.inner(ufl.dot(C_const, _strain(trial)), _strain(test)) * dx(part_id)
        )
        mass_terms.append(rho_const * ufl.inner(trial, test) * dx(part_id))

    AK = assemble_matrix(dfem.form(sum(stiffness_terms)))
    AK.assemble()
    K_dx = _petsc_to_csr(AK)

    AM = assemble_matrix(dfem.form(sum(mass_terms)))
    AM.assemble()
    M_dx = _petsc_to_csr(AM)

    C = _nodal_transform(V, cells, orig, len(points))
    K = (C.T @ K_dx @ C).tocsr()
    K = ((K + K.T) * 0.5).tocsr()
    K.eliminate_zeros()

    M = (C.T @ M_dx @ C).tocsr()
    M = ((M + M.T) * 0.5).tocsr()
    M.eliminate_zeros()

    return K, M, cell_masses


def _csr_to_petsc(mat):
    mat = mat.tocsr()
    return PETSc.Mat().createAIJ(
        mat.shape,
        csr=(
            mat.indptr.astype(PETSc.IntType, copy=False),
            mat.indices.astype(PETSc.IntType, copy=False),
            np.ascontiguousarray(mat.data, dtype=np.float64),
        ),
        comm=MPI.COMM_SELF,
    )


def modes(K, M, fixed, count=20):
    """Solve generalized eigenproblem K u = lam M u via PETSc/SLEPc (SINVERT + MUMPS)."""
    fixed = np.asarray(fixed, dtype=np.int64).ravel()
    if len(fixed):
        blocked = (3 * fixed[:, None] + np.arange(3)).ravel()
        free = np.setdiff1d(np.arange(K.shape[0]), blocked)
    else:
        free = np.arange(K.shape[0])

    k = K[free][:, free].tocsr()
    m = M[free][:, free].tocsr()

    pk = _csr_to_petsc(k)
    pm = _csr_to_petsc(m)
    solver = SLEPc.EPS().create(MPI.COMM_SELF)
    vec = prod = None
    try:
        solver.setOperators(pk, pm)
        solver.setProblemType(SLEPc.EPS.ProblemType.GHEP)
        solver.setTolerances(1e-10, 500)
        solver.setTarget(0.0)
        solver.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_REAL)
        st = solver.getST()
        st.setType(SLEPc.ST.Type.SINVERT)
        ksp = st.getKSP()
        ksp.setType("preonly")
        pc = ksp.getPC()
        pc.setType("lu")
        pc.setFactorSolverType("mumps")
        ncv = min(len(free), max(2 * count + 12, count + 16))
        solver.setDimensions(count, ncv, ncv)
        solver.solve()
        if solver.getConverged() < count:
            raise RuntimeError(f"Only {solver.getConverged()} eigenpairs converged (requested {count})")

        vec = pm.createVecRight()
        prod = vec.duplicate()
        lam = np.empty(count, dtype=np.float64)
        v = np.empty((len(free), count), dtype=np.float64)
        for j in range(count):
            lam[j] = solver.getEigenpair(j, vec).real
            pm.mult(vec, prod)
            norm = np.sqrt(vec.dot(prod))
            v[:, j] = vec.array / norm
    finally:
        for obj in (vec, prod, solver, pk, pm):
            if obj is not None:
                obj.destroy()

    order = lam.argsort()
    lam, v = lam[order], v[:, order]
    if not np.all(lam > 0):
        raise ValueError("Nonpositive eigenvalue: check supports and connectivity")
    mv = m @ v
    np.testing.assert_allclose(v.T @ mv, np.eye(count), atol=1e-7)
    residual = np.linalg.norm(k @ v - mv * lam, axis=0) / np.linalg.norm(mv * lam, axis=0)
    if not np.all(residual < 1e-4):
        raise ArithmeticError(f"Excessive relative residual: {residual}")
    u = np.zeros((K.shape[0], count), dtype=np.float64)
    u[free] = v
    return np.sqrt(lam) / (2 * np.pi), u.reshape(-1, 3, count), residual
