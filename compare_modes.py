"""Read-only comparisons on the common Hex20 mesh."""
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import pyvista as pv
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_hybrid"
POPULATED = ROOT / "results_populated"
DEVICE_PARTS = {"板与元件": [2, 5, 6, 7, 8, 9], "PCB": [2], "电容 C1": [5],
                "电容 C2": [6], "电感 L1": [7], "电感 L2": [8], "芯片 U1": [9],
                "铝壳": [1], "上盖": [4], "隐藏上盖": [1, 2, 5, 6, 7, 8, 9],
                "整机": [1, 2, 4, 5, 6, 7, 8, 9]}
PARTS = {"PCB": [2], "整机": [1, 2, 3, 4], "隐藏上盖": [1, 2, 3],
         "铝壳": [1], "上盖": [4], "螺丝": [3]}
COMPONENTS = {"Z": 2, "X": 0, "Y": 1, "合位移": None}


def table(name, *, populated=False):
    folder = POPULATED if populated else OUT
    return np.genfromtxt(folder / f"{name}.csv", delimiter=",", names=True)


def summary():
    data, runs = table("comparison"), table("convergence")
    n = data["FEM_mode"]
    fig, axes = plt.subplots(3, 2, figsize=(13, 13), layout="constrained")
    a, b, c, d, e, f = axes.flat
    a.bar(n-.19, data["FEM_Hz"], .38, label="FEM", color="#17658a")
    a.bar(n+.19, data["ROM_Hz"], .38, label="CB + Ritz", color="#eb9445")
    a.set(title="Matched eigenfrequencies", ylabel="Hz")
    a.legend()
    b.bar(n, data["error_pct"], color="#17877b")
    b.set(title="Signed frequency difference", ylabel="(ROM / FEM - 1) × 100 [%]")
    for ax in (a, b):
        ax.set(xticks=n, xlabel="FEM mode")
    for ax, name, title in [(c, "mac", "Raw mass MAC · first 20 ROM modes"),
                            (d, "aligned_mac", "Matched and aligned mass MAC")]:
        matrix = np.loadtxt(OUT / f"{name}.csv", delimiter=",")[:, :len(n)]
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
        ticks = np.arange(0, len(n), 2)
        ax.set(title=title, xticks=ticks, xticklabels=ticks+1, yticks=ticks, yticklabels=ticks+1,
               ylabel="FEM mode", xlabel="ROM rank" if name == "mac" else "Aligned ROM (FEM order)")
        fig.colorbar(image, ax=ax, shrink=.78)
    x = np.arange(len(runs))
    labels = [f"{int(r['degree'])}/{int(r['CB_modes'])}\n{int(r['DOFs'])}" for r in runs]
    e.semilogy(x, runs["max_abs_pct"], "o-", label="Max")
    e.semilogy(x, runs["mean_abs_pct"], "s-", label="Mean")
    e.set(title="Convergence · absolute frequency error", ylabel="% (log scale)")
    e.legend()
    f.semilogy(x, 1-runs["min_cos2"], "o-", color="#9962a1")
    f.set(title="Worst modal subspace mismatch", ylabel="1 − min cos² θ")
    for ax in (e, f):
        ax.set(xticks=x, xticklabels=labels, xlabel="PCB degree / CB modes · DOFs below")
        ax.grid(alpha=.25)
    return fig


@lru_cache(maxsize=2)
def meshes(populated=False):
    fem = pv.read((POPULATED / "fem" if populated else ROOT / "results_lid") / "assembly.vtu")
    rom = pv.read((POPULATED / "cb" if populated else OUT) / "assembly.vtu")
    for attr in ("points", "cells", "celltypes"):
        np.testing.assert_array_equal(getattr(fem, attr), getattr(rom, attr))
    np.testing.assert_array_equal(fem.cell_data["part"], rom.cell_data["part"])
    return fem, rom


@lru_cache(maxsize=6)
def surface(part, populated=False):
    fem, _ = meshes(populated)
    grid = fem.copy(deep=False)
    grid.point_data["node_id"] = np.arange(grid.n_points)
    parts = DEVICE_PARTS if populated else PARTS
    body = grid.extract_cells(np.isin(grid.cell_data["part"], parts[part]))
    skin = body.extract_surface(nonlinear_subdivision=1).triangulate()
    ids = skin.point_data["node_id"]
    np.testing.assert_allclose(skin.points, fem.points[ids], atol=1e-12)
    return ids, skin.faces.reshape(-1, 4)[:, 1:].T


def compare(mode=17, part="PCB", component="Z", amplitude=4., whole=False, difference=False,
            *, populated=False):
    if mode not in range(1, 21):
        raise ValueError("FEM mode must be 1–20")
    row = table("comparison", populated=populated)[mode-1]
    fem, rom = meshes(populated)
    ids, triangles = surface(part, populated)
    left = fem.point_data[f"mode_{mode:02d}"]
    # The seven-body VTU already stores matched, aligned fields in FEM order.
    right = rom.point_data[f"mode_{mode:02d}" if populated else f"aligned_{mode:02d}"]
    peak = max(np.linalg.norm(u if whole else u[ids], axis=1).max() for u in (left, right))
    if not peak > 0:
        raise ValueError("Selected region has no motion")
    left, right = left[ids]/peak, right[ids]/peak
    delta = right-left
    delta_max = np.linalg.norm(delta, axis=1).max()
    if populated:
        label = f"CB {int(row['CB_mode'])} · {row['CB_Hz']:.4f} Hz"
        metric = f"MAC {row['MAC']:.8f}"
    else:
        label = f"CB + Ritz {int(row['ROM_mode'])} · {row['ROM_Hz']:.3f} Hz"
        metric = f"aligned MAC {row['aligned_MAC']:.6f}"
    titles = [f"FEM {mode} · {row['FEM_Hz']:.4f} Hz", label]
    if difference:
        titles[1] = "CB − FEM · 原始几何上的差值" if populated else "ROM − FEM · error on original geometry"
    fig = make_subplots(rows=1, cols=2, specs=[[{"type":"scene"}]*2],
                        subplot_titles=titles, horizontal_spacing=.025)
    axis = COMPONENTS[component]
    for col, u in enumerate((left, right), 1):
        error = col == 2 and difference
        field = delta if error else u
        colors = np.linalg.norm(field, axis=1) if axis is None else field[:, axis]
        limit = max(float(np.abs(colors).max()), 1e-15) if error else 1.
        x, y, z = (fem.points[ids]*1000 + (0 if error else amplitude*u)).T
        i, j, k = triangles
        fig.add_trace(go.Mesh3d(
            x=x, y=y, z=z, i=i, j=j, k=k, intensity=colors,
            colorscale="Viridis" if axis is None else "RdBu_r",
            cmin=0 if axis is None else -limit, cmax=limit,
            showscale=col == 2 or difference,
            colorbar=dict(title="Δ/ref" if error else "u/ref", len=.58,
                          x=.435 if col == 1 else .99, thickness=12),
            lighting=dict(ambient=.8, diffuse=.45, specular=.05),
            hovertemplate="x=%{x:.2f} y=%{y:.2f} z=%{z:.2f} mm<br>value=%{intensity:.5g}<extra></extra>"),
            row=1, col=col)
    xyz = fem.points[ids]*1000
    padding = abs(amplitude) + 1
    ranges = np.column_stack((xyz.min(0)-padding, xyz.max(0)+padding))
    fig.update_scenes(aspectmode="data", camera_eye=dict(x=1.1,y=-1.4,z=1.2),
                      xaxis=dict(title="X mm", range=ranges[0]),
                      yaxis=dict(title="Y mm", range=ranges[1]),
                      zaxis=dict(title="Z mm", range=ranges[2]))
    fig.update_layout(height=530, margin=dict(l=0,r=55,t=100,b=0), template="plotly_white",
                      title=f"{part} · {component} | Δf {row['error_pct']:+.4f}% | "
                            f"{metric} | max ‖Δu‖/ref {delta_max:.3%}")
    return fig


if __name__ == "__main__":
    summary().savefig(OUT / "comparison.png", dpi=160)
