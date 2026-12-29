import unittest

import numpy as np

from model import mesh
from populated import pads
from research.layouts import design, parameters


class LayoutTests(unittest.TestCase):
    def test_family_split_clearances_and_sampling(self):
        rows = design()
        self.assertEqual(len(rows), 100)
        self.assertEqual(rows, design())
        dims = np.array([r["geometry_mm"] for r in rows[::5]])
        np.testing.assert_allclose(dims.min(0), [100, 100, 22])
        np.testing.assert_allclose(dims.max(0), [160, 160, 40])
        self.assertTrue(np.all(dims[:, 0] != dims[:, 1]))
        for family in set(r["family_id"] for r in rows):
            group = [r for r in rows if r["family_id"] == family]
            self.assertEqual(len({r["split"] for r in group}), 1)
            self.assertEqual(len({tuple(r["geometry_mm"]) for r in group}), 1)
            self.assertEqual(len({tuple(np.ravel(r["xy_mm"])) for r in group}), 5)
        for row in rows:
            packages = parameters(row)["packages"]
            for i, p in enumerate(packages):
                self.assertLess(p.center[2]*1000+p.size[2], row["geometry_mm"][2]-2)
                for q in packages[:i]:
                    gap = abs(p.center-q.center)*1000-(np.array(p.size)+q.size)/2
                    self.assertGreaterEqual(max(gap[:2]), 2)

    def test_rectangular_mesh_preserves_screw_and_pad_geometry(self):
        rows = design()
        for start in range(0, 100, 5):
            args = parameters(rows[start])
            x, y, height = rows[start]["geometry_mm"]
            p, c, t, fixed = mesh(21, 2, lid=True, inner_axes=args["inner_axes"], rim=height-2)
            board = p[np.unique(c[t == 2])]
            np.testing.assert_allclose(np.ptp(board, axis=0)*1000, [x, y, 1])
            np.testing.assert_allclose(np.ptp(p, axis=0)*1000, [x+20, y+20, height])
            for center in args["screw_centers"]:
                np.testing.assert_allclose([x/2, y/2]-abs(center[:2])*1000, [5, 5])
                self.assertLess(np.linalg.norm(p[fixed, :2]-center[:2], axis=1).min(), 1e-10)
            for row in rows[start:start+5]:
                ports = np.vstack([pkg.ports for pkg in parameters(row)["packages"]])
                groups = pads(board, ports, .013)
                self.assertEqual([len(g) for g in groups], [5]*12)
                self.assertEqual(len(np.unique(np.concatenate(groups))), 60)
