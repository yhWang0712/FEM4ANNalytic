import unittest

import numpy as np

from joints import CENTERS, joint_matrix, rigid_map
from populated import PACKAGES, constrain, hex_rule, package_solid, pads
from fem import element, quadrature
from model import REFERENCE


class JointTests(unittest.TestCase):
    def test_skfem_hex_order_and_anisotropy(self):
        xyz = REFERENCE * [.003, .002, .00025]
        xyz[8, 1] += .00015
        for a, b in zip(element(xyz, 2, hex_rule()), element(xyz, 2, list(quadrature()))):
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-14*np.max(abs(b)))

    def test_package_ports_preserve_rigid_motion(self):
        for pkg in PACKAGES:
            p, _, k, m = package_solid(pkg)
            groups = pads(p, pkg.ports, pkg.center[2])
            _, mr, E, n = constrain(p, k, m, np.array([], int), pkg.ports, groups)
            free = np.setdiff1d(np.arange(len(p)), np.concatenate(groups))
            spin = np.array([.03, -.01, .02])
            v = np.zeros(mr.shape[0])
            v[:n] = np.column_stack([np.cross(spin, pkg.ports),
                                     np.tile(spin, (len(groups), 1))]).ravel()
            v[n:] = np.cross(spin, p[free]).ravel()
            u = E @ v
            np.testing.assert_allclose(u, np.cross(spin, p).ravel(), atol=1e-15)
            self.assertLess(np.linalg.norm(k @ u), 1e-7)
            np.testing.assert_allclose(v @ (mr @ v), u @ (m @ u))

    def test_reference_point_motion(self):
        arms = np.array([[.001, .002, 0], [0, .001, -.004], [-.003, 0, .001], [.004, 0, 0]])
        mapping, owner = rigid_map(CENTERS + arms, CENTERS)
        motion = np.arange(24.).reshape(4, 6)
        np.testing.assert_array_equal(owner, np.arange(4))
        np.testing.assert_allclose((mapping @ motion.ravel()).reshape(4, 3),
                                   motion[:, :3] + np.cross(motion[:, 3:], arms))

    def test_independent_springs_and_equal_opposite_forces(self):
        k = np.arange(1., 25.).reshape(4, 6)
        stiffness = joint_matrix(k, 144, 72)
        q = np.random.default_rng(5).normal(size=144)
        force = stiffness @ q
        np.testing.assert_allclose(force[:24], k.ravel() * (q[:24] - q[72:96]))
        np.testing.assert_allclose(force[:72], -force[72:])
        np.testing.assert_array_equal(force[24:72], 0)
        q[72:96] = q[:24]
        np.testing.assert_allclose(stiffness @ q, 0, atol=1e-13)
        with self.assertRaises(ValueError):
            joint_matrix(-k, 144, 72)
