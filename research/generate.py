"""Generate full-FEM reference A only. Run from the repository root as a module."""
import argparse
import hashlib
import json
import platform
import resource
import sys
import traceback
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from fem import modes
from model import MATERIALS
from populated import GAP, PACKAGES, PITCH, ROOT, build, couple, pads
from research.layouts import SEED, design, parameters


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def baseline():
    files = ["results_lid/frequencies.csv", "results_hybrid/convergence.csv",
             "results_joints/validation.csv"]
    lid, hybrid, joints = [np.genfromtxt(ROOT/f, delimiter=",", names=True) for f in files]
    metrics = [lid["frequency_Hz"][0], hybrid["max_abs_pct"][-1],
               abs(joints["error_pct"]).max(), joints["min_cos2"].min()]
    np.testing.assert_allclose(metrics, [144.59416149, .51687821, .0002557543, .99999962],
                               rtol=0, atol=1e-7)
    save(ROOT/"research/baseline.json", dict(files={f: digest(ROOT/f) for f in files},
                                            lid_hz=metrics[0], hybrid_max_pct=metrics[1],
                                            joints_max_pct=metrics[2], joints_min_cos2=metrics[3]))


def observations(points, geometry, dims):
    # Relative 7 x 7 targets on the PCB, base and lid; actual sampled locations are saved.
    length, width, height = dims
    uv = np.array(np.meshgrid(*[np.linspace(-.8, .8, 7)]*2)).reshape(2, -1).T
    indices = []
    for z, size in [(13, [length, width]), (0, [length+20, width+20]),
                    (height, [length+20, width+20])]:
        face = np.flatnonzero(np.isclose(points[:, 2], z*.001, atol=1e-10, rtol=0))
        if z == 13:
            face = face[face < len(geometry[0][0])]
        tree = cKDTree(points[face, :2])
        _, near = tree.query(uv*np.array(size)*.0005)
        indices.extend(face[near])
    offset = sum(len(g[0]) for g in geometry[:2])
    for p, _, _ in geometry[2:]:
        top = np.r_[p[:, :2].mean(axis=0), p[:, 2].max()]
        indices.append(offset + np.linalg.norm(p-top, axis=1).argmin())
        offset += len(p)
    if len(set(indices)) != 152:
        raise ValueError("Missing or duplicate observation nodes")
    return np.array(indices)


def solve(row, path):
    start = perf_counter()
    kwargs = parameters(row)
    pkgs = kwargs["packages"]
    bodies, geometry = build(**kwargs)
    ports = np.vstack([p.ports for p in pkgs])
    groups = pads(geometry[0][0], ports, .013)
    if any(len(group) != 5 for group in groups):
        raise ValueError("PCB pad stencil changed")
    K, M = couple(bodies, pkgs)
    E = sparse.block_diag([b[2] for b in bodies], format="csr")
    del bodies
    hz, u, residual = modes(K, M, np.array([], int))
    vectors = (E @ u.reshape(-1, 20)).T.reshape(20, -1, 3)
    points = np.vstack([g[0] for g in geometry])
    offsets = np.cumsum([0]+[len(g[0]) for g in geometry])
    cells = np.vstack([g[1]+offset for g, offset in zip(geometry, offsets)])
    parts = np.concatenate([g[2] for g in geometry])
    ids = observations(points, geometry, row["geometry_mm"])
    if not np.isfinite(vectors).all() or not np.isfinite(hz).all():
        raise ArithmeticError("Invalid FEM result")
    mesh_id = hashlib.sha256()
    for a in (points, cells, parts):
        mesh_id.update(a.tobytes())
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, points_m=points, hex20=cells, part=parts, vectors=vectors,
                 frequencies_hz=hz, residual=residual, observation_map=ids,
                 ports_m=np.vstack([kwargs["screw_centers"], ports]),
                 pcb_pad_nodes=np.stack(groups))
    path.with_suffix(".tmp").replace(path)
    return dict(**row, file=path.name, sha256=digest(path), mesh_hash=mesh_id.hexdigest(),
                basis_hash=None, fidelity="synthetic_A_full_FEM", dofs=K.shape[0],
                nodes=len(points), cells=len(cells), max_residual=float(residual.max()),
                seconds=perf_counter()-start, frequencies_hz=hz.tolist())


def collect(folder, rows):
    entries, obs, xyz = [], [], []
    for row in rows:
        path = folder/(row["layout_id"]+".npz")
        entry = json.loads(path.with_suffix(".json").read_text())
        if any(entry[k] != v for k, v in row.items()) or digest(path) != entry["sha256"]:
            raise ValueError(f"Layout or file changed: {path}")
        with np.load(path, allow_pickle=False) as d:
            ids = d["observation_map"]
            np.testing.assert_array_equal(d["frequencies_hz"], entry["frequencies_hz"])
            vectors = d["vectors"]
            if vectors.shape != (20, entry["nodes"], 3):
                raise ValueError(f"Unexpected displacement array: {path}")
            obs.append(vectors[:, ids, :])
            xyz.append(d["points_m"][ids])
        entries.append(entry)
    features = np.array([r["geometry_mm"]+np.ravel(r["xy_mm"]).tolist() for r in rows])
    labels = np.array([r["frequencies_hz"] for r in entries])
    split = np.array([r["split"] for r in rows])
    names = np.array([r["layout_id"] for r in rows])
    fields = ["length_mm", "width_mm", "height_mm"] + [
        f"{pkg.name}_{axis}_mm" for pkg in PACKAGES for axis in "xy"]
    np.savez(folder/"training.npz", X_mm=features, feature_names=fields, frequencies_hz=labels,
             vectors=obs, observation_xyz_m=xyz, layout_id=names, split=split,
             family_id=[r["family_id"] for r in rows])
    np.savetxt(folder/"summary.csv", np.column_stack([names, split, features, labels]),
               fmt="%s", delimiter=",", comments="", header=",".join(
                   ["layout_id", "split"]+fields+[f"f{i:02d}_Hz" for i in range(1,21)]))
    (folder/"manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in entries))


def run(folder, full):
    folder.mkdir(parents=True, exist_ok=True)
    rows = design()
    inputs = ["model.py", "fem.py", "joints.py", "populated.py", "hybrid.py",
              "joint_stiffness.csv", "research/layouts.py", "research/generate.py"]
    hashes = {name: digest(ROOT/name) for name in inputs}
    status_file = folder.parent/"status.json"
    versions = {name: version(name) for name in ("numpy", "scipy", "scikit-fem", "meshio")}
    if status_file.exists():
        old = json.loads(status_file.read_text())
        if old["state"] == "passed" or old["inputs_sha256"] != hashes or old["versions"] != versions:
            raise ValueError("Completed run or changed inputs: use a new run ID")
    elif full:
        raise ValueError("Run the pilot first")
    else:
        baseline()
        save(folder/"design.json", rows)
        save(folder/"splits.json", {s: [r["layout_id"] for r in rows if r["split"] == s]
                                    for s in ("train", "validation", "test")})
        save(folder/"constants.json", dict(seed=SEED, units="SI unless suffixed", pitch_mm=PITCH,
             gap_mm=GAP, board_thickness_mm=1, lid_mm=2, shell_xy_extra_mm=20,
             screw_inset_mm=5, process="fixed six-axis elastic joints; massless solder",
             screws=np.loadtxt(ROOT/"joint_stiffness.csv", delimiter=",", skiprows=1).tolist(),
             materials={name: dict(rho=rho, C_Pa=C.tolist()) for name, rho, C in MATERIALS.values()},
             packages=[{k: v for k, v in asdict(p).items() if k != "grid"} for p in PACKAGES]))
    if rows != json.loads((folder/"design.json").read_text()):
        raise ValueError("Design differs from frozen run")
    status = dict(phase="P4 synthetic A only", run_id=folder.parent.name,
                  state="running", inputs_sha256=hashes,
                  config="dataset/constants.json", seed=SEED, versions=versions,
                  device=platform.platform(), python=sys.version, commands=sys.argv,
                  artifacts=["dataset"], metrics={}, failures=[], next="review pilot")
    def update():
        status["metrics"]["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024)
        save(status_file, status)
        save(ROOT/"research/status.json", status)
    update()
    try:
        selection = rows if full else rows[:60:5]
        for row in selection:
            path = folder/(row["layout_id"]+".npz")
            meta = path.with_suffix(".json")
            if not meta.exists():
                entry = solve(row, path)
                save(meta, entry)
                print(row["layout_id"], entry["dofs"], round(entry["seconds"], 2),
                      "s", entry["max_residual"], flush=True)
            status["metrics"]["completed"] = len(list(folder.glob("F*_L*.json")))
            update()
        if full:
            collect(folder, rows)
            status.update(state="passed", next="CB verification; not training")
        else:
            status.update(state="pending", next="approve remaining FEM computations")
    except Exception:
        status.update(state="blocked", failures=[traceback.format_exc()])
        raise
    finally:
        update()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not args.run_id.isidentifier():
        parser.error("run_id must be an identifier")
    run(ROOT/"research/runs"/args.run_id/"dataset", args.full)
