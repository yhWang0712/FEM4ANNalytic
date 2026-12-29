"""Build reusable, label-independent CB blocks and project reference fields separately."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import linalg, sparse

from hybrid import ROOT, cb_basis, symmetric
from populated import build, couple
from research.generate import digest, save
from research.layouts import parameters


SOURCE = ROOT/"research/runs/ecu100_v2"
DATA = SOURCE/"dataset"
OUT = ROOT/"research/runs/shared12"
CACHE = OUT/"cache"
COUNTS = (64, 48, 8, 8, 8, 8, 8)


def dataset():
    status = json.loads((SOURCE/"status.json").read_text())
    if any(digest(ROOT/name) != sha for name, sha in status["inputs_sha256"].items()):
        raise ValueError("FEM code or joint parameters differ from the frozen run")
    rows = json.loads((DATA/"design.json").read_text())
    splits = json.loads((DATA/"splits.json").read_text())
    families = {}
    for group, size in (("train", 70), ("validation", 15), ("test", 15)):
        ids = [r["layout_id"] for r in rows if r["split"] == group]
        if ids != splits[group] or len(set(ids)) != size:
            raise ValueError("Unexpected frozen split")
    for r in rows:
        if families.setdefault(r["family_id"], r["split"]) != r["split"]:
            raise ValueError("Overlapping geometries")
    return rows


def block_ids(row):
    return [row["layout_id"], row["family_id"], "C", "C", "L", "L", "U"]


def store(path, **fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **fields)
    tmp.replace(path)


def reduce_body(body, count, path):
    k, m, expand, n = body
    if not path.exists():
        psi, phi, _ = cb_basis(k, m, np.arange(n, k.shape[0]), np.arange(n), count)
        T = np.vstack([np.eye(n, n+count), np.column_stack([psi, phi])])
        store(path, T=T, K=symmetric(T.T @ (k @ T)), M=symmetric(T.T @ (m @ T)))
    with np.load(path) as block:
        T, kr, mr = block["T"], block["K"], block["M"]
    if T.shape != (k.shape[0], n+count):
        raise ValueError(f"Incompatible block: {path}")
    # Identical package instances are translated, not rotated. Check reuse on this mesh.
    if count == 8:
        for a, ar in ((k, kr), (m, mr)):
            np.testing.assert_allclose(T.T @ (a @ T), ar, atol=1e-12*np.abs(ar).max(), rtol=1e-8)
    return T, kr, mr


def recover(expand, n, xyz):
    """Undo the port expansion on the reference vectors, including the angular DOFs."""
    R = expand[:, :n]
    q = expand.T @ xyz
    q[:n] = linalg.solve((R.T @ R).toarray(), q[:n], assume_a="pos")
    np.testing.assert_allclose(expand @ q, xyz, atol=1e-9, rtol=1e-9)
    return q


def prepare(row):
    name = row["layout_id"]
    args = parameters(row)
    bodies, geometry = build(**args)
    path = DATA/(name+".npz")
    if json.loads(path.with_suffix(".json").read_text())["sha256"] != digest(path):
        raise ValueError(f"FEM data changed: {name}")
    with np.load(path) as ref:
        np.testing.assert_array_equal(ref["points_m"], np.vstack([g[0] for g in geometry]))
        xyz = ref["vectors"].reshape(20, -1).T
        hz = ref["frequencies_hz"]
    projections, blocks, counterpart = [], [], []
    gram = np.zeros((20, 20))
    start = offset = 0
    for body, count, key in zip(bodies, COUNTS, block_ids(row)):
        k, m, expand, n = body
        T, kr, mr = reduce_body(body, count, CACHE/(key+".npz"))
        end = start + expand.shape[0]
        u = recover(expand, n, xyz[start:end])
        mu = m @ u
        gram += u.T @ mu
        projections.append(mu.T @ T)
        blocks.append((sparse.csr_matrix(kr), sparse.csr_matrix(mr), None, n))
        if offset:
            counterpart.extend(range(offset, offset+n))
        offset += len(kr)
        start = end
    np.testing.assert_allclose(gram, np.eye(20), atol=1e-7)
    # Extract the 96 spring entries from the existing assembly rather than reordering them.
    K, M = couple(blocks, args["packages"])
    K0 = linalg.block_diag(*[b[0].toarray() for b in blocks])
    left = np.arange(96)
    right = np.array(counterpart)
    springs = -np.asarray(K[left, right]).ravel()
    J = np.eye(offset)[left] - np.eye(offset)[right]
    np.testing.assert_allclose(K0 + J.T @ (springs[:, None]*J), K.toarray(), atol=1e-6)
    store(CACHE/(name+"_system.npz"), K0=K0, M=M.toarray(), right=right, springs=springs,
          cross=np.hstack(projections), hz=hz)


def reconstruct(row, v):
    bodies, _ = build(**parameters(row))
    xyz = []
    start = 0
    for body, key in zip(bodies, block_ids(row)):
        with np.load(CACHE/(key+".npz")) as data:
            T = data["T"]
        end = start + T.shape[1]
        xyz.append(body[2] @ (T @ v[start:end]))
        start = end
    return np.vstack(xyz).T.reshape(len(v.T), -1, 3)


def main():
    rows = dataset()
    CACHE.mkdir(parents=True, exist_ok=True)
    info = dict(counts=list(COUNTS), design=digest(DATA/"design.json"),
                source=digest(SOURCE/"status.json"), builder=digest(Path(__file__)))
    meta = CACHE/"config.json"
    if meta.exists() and json.loads(meta.read_text()) != info:
        raise ValueError("Cache version mismatch")
    save(meta, info)
    for i, row in enumerate(rows):
        if not (CACHE/(row["layout_id"]+"_system.npz")).exists():
            t = perf_counter()
            prepare(row)
            if i % 5 == 4 or i == 0:
                print(i+1, row["layout_id"], round(perf_counter()-t, 2), "s", flush=True)


if __name__ == "__main__":
    main()
