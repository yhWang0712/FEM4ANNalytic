"""Audit all saved labels against the frozen layout; no solving or fitting."""
import argparse
import json
from pathlib import Path

import meshio
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from research.generate import digest, save
from research.layouts import design, parameters


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def check(folder):
    rows = [json.loads(line) for line in (folder/"manifest.jsonl").read_text().splitlines()]
    frozen = json.loads((folder/"design.json").read_text())
    require(design() == frozen and len(rows) == len(frozen) == 100, "DOE mismatch")
    splits = json.loads((folder/"splits.json").read_text())
    require(len({r["mesh_hash"] for r in rows}) == 100, "Duplicate mesh")
    families = {}
    for split, count in [("train", 70), ("validation", 15), ("test", 15)]:
        subset = [r for r in rows if r["split"] == split]
        require(len(subset) == count and [r["layout_id"] for r in subset] == splits[split], split)
        for r in subset:
            require(families.setdefault(r["family_id"], split) == split, "Family leakage")
    require(len(families) == 20, "Incomplete design")
    with np.load(folder/"training.npz") as data:
        x, y, v = data["X_mm"], data["frequencies_hz"], data["vectors"]
        xyz = data["observation_xyz_m"]
        require(x.shape == (100, 13) and y.shape == (100, 20)
                and v.shape == (100, 20, 152, 3) and xyz.shape == (100, 152, 3),
                "Unexpected training shape")
        require(np.all(np.isfinite(y)) and y.min() > 0 and np.all(np.diff(y) >= 0),
                "Invalid frequencies")
        for name in ("split", "layout_id", "family_id"):
            np.testing.assert_array_equal(data[name], [r[name] for r in rows])
    csv = np.loadtxt(folder/"summary.csv", delimiter=",", skiprows=1, usecols=range(2, 35))
    np.testing.assert_array_equal(csv, np.c_[x, y])
    for i, (row, ref) in enumerate(zip(rows, frozen)):
        path = folder/row["file"]
        require(all(row[k] == val for k, val in ref.items()) and digest(path) == row["sha256"], path)
        np.testing.assert_array_equal(x[i], np.r_[ref["geometry_mm"], np.ravel(ref["xy_mm"])])
        with np.load(path) as d:
            p, cells, part = d["points_m"], d["hex20"], d["part"]
            u, ids = d["vectors"], d["observation_map"]
            require(cells.shape == (len(part), 20) and cells.min() >= 0
                    and cells.max() < len(p) and u.shape == (20, len(p), 3), path)
            require(np.isfinite(u).all() and np.isfinite(p).all()
                    and np.all(d["residual"] < 1e-4) and len(set(ids)) == 152, path)
            np.testing.assert_array_equal(y[i], d["frequencies_hz"])
            np.testing.assert_array_equal(v[i], u[:, ids])
            np.testing.assert_array_equal(xyz[i], p[ids])
            args = parameters(ref)
            ports = np.vstack([args["screw_centers"], *[a.ports for a in args["packages"]]])
            np.testing.assert_allclose(d["ports_m"], ports, atol=1e-12)
            require(np.unique(d["pcb_pad_nodes"]).size == 60, path)
            np.testing.assert_allclose(np.ptp(p, axis=0)*1000, x[i, :3]+[20, 20, 0])
            pcb = p[np.unique(cells[part == 2])]
            np.testing.assert_allclose(np.ptp(pcb, axis=0)*1000, np.r_[x[i, :2], 1])
            for j, pkg in enumerate(args["packages"]):
                nodes = p[np.unique(cells[part == 5+j])]*1000
                np.testing.assert_allclose(np.ptp(nodes, axis=0), pkg.size)
                np.testing.assert_allclose(nodes.mean(0)[:2], ref["xy_mm"][j], atol=1e-9)
                require(nodes[:, 2].max() < x[i, 2]-2, path)
    metrics = dict(cases=len(rows), families=len(families), modes=int(y.size),
                   max_residual=max(r["max_residual"] for r in rows),
                   dofs=[min(r["dofs"] for r in rows), max(r["dofs"] for r in rows)],
                   solve_pipeline_seconds=sum(r["seconds"] for r in rows),
                   design_correlation=np.corrcoef(x[::5, :3].T).tolist(),
                   training_sha256=digest(folder/"training.npz"))
    save(folder/"quality.json", metrics)
    print(metrics)


def plot_design(folder):
    rows = json.loads((folder/"design.json").read_text())
    fig = Figure(figsize=(13, 7), layout="constrained")
    axes = fig.subplots(2, 3)
    colors = {"train": "#076b68", "validation": "#ae4d16", "test": "#514595"}
    for ax, (a, b) in zip(axes[0], [(0, 1), (0, 2), (1, 2)]):
        for split, color in colors.items():
            dims = np.array([r["geometry_mm"] for r in rows[::5] if r["split"] == split])
            ax.scatter(dims[:, a], dims[:, b], color=color, label=split, s=45)
        labels = ["PCB X (mm)", "PCB Y (mm)", "Case height incl. lid (mm)"]
        ax.set(xlabel=labels[a], ylabel=labels[b])
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    for ax, row in zip(axes[1], rows[:3]):
        length, width, _ = row["geometry_mm"]
        args = parameters(row)
        ax.set(xlim=(-length/2, length/2), ylim=(-width/2, width/2),
               title=row["layout_id"], aspect="equal", xlabel="X (mm)", ylabel="Y (mm)")
        ax.set_facecolor("#e4f4ee")
        ax.scatter(*args["screw_centers"][:, :2].T*1000, color="#536378")
        for pkg, (x, y) in zip(args["packages"], row["xy_mm"]):
            w, h, _ = pkg.size
            color = {"C": "#2176a1", "L": "#bd5418", "U": "#493d75"}[pkg.name[0]]
            ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, color=color))
            ax.text(x, y, pkg.name, color="white", ha="center", va="center", fontsize=8)
    fig.suptitle("20 geometries × 5 layouts | 3 examples on the same PCB", fontsize=16)
    fig.savefig(folder/"design.png", dpi=140)


def export(path):
    with np.load(path) as d:
        meshio.write_points_cells(path.with_suffix(".vtu"), d["points_m"],
                                  [("hexahedron20", d["hex20"])],
                                  point_data={f"mode_{i:02d}": u for i, u in enumerate(d["vectors"], 1)},
                                  cell_data={"part": [d["part"]]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--vtu", help="Also export one layout ID, e.g. F01_L1")
    args = parser.parse_args()
    check(args.folder)
    plot_design(args.folder)
    if args.vtu:
        if args.vtu not in {r["layout_id"] for r in design()}:
            parser.error("Unknown layout ID")
        export(args.folder/(args.vtu+".npz"))
