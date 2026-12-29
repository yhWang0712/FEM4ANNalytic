import unittest

import numpy as np
from scipy.sparse.csgraph import connected_components

from model import MATERIALS, REFERENCE, mesh
from fem import assemble, element, quadrature


class SolidTests(unittest.TestCase):
    def test_lid_mass_and_bonded_rim(self):
        p, cells, parts, fixed = mesh(5, 2, lid=True)
        lid = cells[parts == 4]
        rim = np.flatnonzero(np.isclose(p[:, 2], .020) & (np.abs(p[:, :2]).max(axis=1) >= .073))
        np.testing.assert_array_equal(np.intersect1d(lid, cells[parts != 4]), rim)
        self.assertGreater(len(rim), 0)
        self.assertEqual(np.intersect1d(lid, fixed).size, 0)
        _, _, mass = assemble(p, cells, parts)
        np.testing.assert_allclose(mass[parts == 4].sum(), .15**2 * .002 * 2700)

    def test_rigid_modes_and_anisotropic_patch(self):
        xyz = REFERENCE @ np.array([[2., .2, 0], [0, 3, 0], [0, .1, .5]])
        k, m = element(xyz, 2, list(quadrature()))
        self.assertEqual(np.linalg.matrix_rank(k), 54)
        rotation = np.cross([1., 2., 3.], xyz).ravel()
        self.assertLess(np.linalg.norm(k @ rotation) / np.linalg.norm(k), 1e-12)
        grad = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]])
        displacement = (xyz @ grad.T).ravel()
        strain = np.array([1., 5., 9., 6., 14., 10.])
        expected = 24 * strain @ MATERIALS[2][2] @ strain
        np.testing.assert_allclose(displacement @ k @ displacement, expected, rtol=1e-12)
        np.testing.assert_allclose(m.sum(), 24 * 2920)

    def test_bonded_assembly_and_mounts(self):
        p, cells, parts, fixed = mesh(5, 1)
        k, _, mass = assemble(p, cells, parts)
        self.assertEqual(connected_components(k, return_labels=False), 1)
        radius = np.linalg.norm(np.abs(p[:, :2]) - .06, axis=1)
        expected = np.flatnonzero((p[:, 2] == 0) & (radius <= .00400001))
        np.testing.assert_array_equal(fixed, expected)
        volumes = np.array([150**2*3 + (150**2-146**2)*17 + 4*np.pi*(4**2*9-1.5**2*4),
                            130**2-4*np.pi*1.5**2, 4*np.pi*(3**2*2+1.5**2*5)])
        np.testing.assert_allclose(np.bincount(parts, weights=mass)[1:],
                                   volumes * 1e-9 * [2700, 2920, 7850], rtol=.001)


if __name__ == "__main__":
    unittest.main()
