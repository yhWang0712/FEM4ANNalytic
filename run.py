"""Solve the unreduced assembly; export frequencies, 3-D modes and PCB views."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as tri
import meshio
import numpy as np

from fem import assemble, modes
from model import mesh


def plot_surface(path, title, points, faces, freq, u):
    # Use only actual PCB faces; unconstrained Delaunay would fill the holes.
    local = [[0, 1, 7], [1, 2, 3], [3, 4, 5], [5, 6, 7], [1, 3, 5], [1, 5, 7]]
    ids, inverse = np.unique(faces[:, local].ravel(), return_inverse=True)
    surface = tri.Triangulation(*(points[ids, :2].T * 1000), inverse.reshape(-1, 3))
    fig, axes = plt.subplots(5, 4, figsize=(13, 16), layout="constrained")
    for i, ax in enumerate(axes.flat):
        w = u[ids, 2, i]
        scale = np.max(np.linalg.norm(u[:, :, i], axis=1))
        image = ax.tripcolor(surface, w / scale, shading="gouraud", cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set(aspect="equal", title=f"{i+1}   |   {freq[i]:.2f} Hz")
    fig.suptitle(f"Assembly modes  |  {title}, x and y in mm", fontsize=16)
    fig.colorbar(image, ax=axes, shrink=.7, label="uz / peak assembly displacement magnitude")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plots(folder, points, cells, parts, freq, u):
    pcb = cells[(parts == 2) & np.isclose(points[cells[:, 4], 2], .013)]
    base = cells[np.isclose(points[cells[:, 0], 2], 0)]
    plot_surface(folder / "pcb_modes.png", "PCB top", points,
                 pcb[:, [4, 12, 5, 13, 6, 14, 7, 15]], freq, u)
    plot_surface(folder / "housing_modes.png", "Housing bottom", points,
                 base[:, [0, 8, 1, 9, 2, 10, 3, 11]], freq, u)
    lid = cells[(parts == 4) & np.isclose(points[cells[:, 4], 2], .022)]
    if len(lid):
        plot_surface(folder / "lid_modes.png", "Bonded lid top", points,
                     lid[:, [4, 12, 5, 13, 6, 14, 7, 15]], freq, u)
    fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
    bars = ax.bar(np.arange(1, 21), freq, color="#237494")
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set(xticks=np.arange(1, 21), ylim=(0, 1.1 * freq.max()), xlabel="Assembly mode",
           ylabel="Frequency [Hz]", title="PCB, housing and four bonded M3 screws")
    fig.savefig(folder / "frequencies.png", dpi=150)
    plt.close(fig)


def solve(divisions, layers, folder, *, lid=False):
    points, cells, parts, fixed = mesh(divisions, layers, lid=lid)
    print(f"Mesh {divisions}/{layers}: {len(cells)} Hex20, {len(points)} nodes, "
          f"{3*(len(points)-len(fixed))} free DOFs", flush=True)
    K, M, mass = assemble(points, cells, parts)
    masses = np.bincount(parts, weights=mass)[1:]
    print("Mass [g] housing, PCB, steel" + (", lid:" if lid else ":"), masses * 1000, flush=True)
    freq, u, residual = modes(K, M, fixed)
    print("Hz:", freq.round(4), "max residual:", residual.max(), flush=True)
    if folder is not None:
        folder.mkdir(exist_ok=True)
        np.savetxt(folder / "frequencies.csv", np.c_[np.arange(1, 21), freq, residual],
                   delimiter=",", header="mode,frequency_Hz,relative_residual",
                   comments="", fmt=["%d", "%.8f", "%.4e"])
        fields = {f"mode_{i+1:02d}": u[:, :, i] for i in range(20)}
        fields["fixed"] = np.isin(np.arange(len(points)), fixed).astype(np.int32)
        path = folder / "assembly.vtu"
        meshio.write_points_cells(path, points, [("hexahedron20", cells)], point_data=fields,
                                  cell_data={"part": [parts]})
        loaded = meshio.read(path)
        np.testing.assert_array_equal(loaded.cells_dict["hexahedron20"], cells)
        for name, data in fields.items():
            np.testing.assert_array_equal(loaded.point_data[name], data)
        plots(folder, points, cells, parts, freq, u)
    return freq


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-mesh", action="store_true", help="also solve a coarser mesh")
    parser.add_argument("--lid", action="store_true", help="bond a 2 mm aluminium lid to the rim")
    args = parser.parse_args()
    output = Path(__file__).resolve().parent / ("results_lid" if args.lid else "results")
    if args.check_mesh:
        coarse = solve(13, 1, None, lid=args.lid)
    fine = solve(21, 2, output, lid=args.lid)
    if args.check_mesh:
        change = 100 * np.abs(fine - coarse) / fine
        np.savetxt(output / "mesh_check.csv", np.c_[np.arange(1, 21), coarse, fine, change],
                   header="mode,coarse_Hz,fine_Hz,absolute_change_percent", comments="",
                   delimiter=",", fmt=["%d", "%.6f", "%.6f", "%.5f"])
        print(f"Max sorted frequency change: {change.max():.3f}%")
