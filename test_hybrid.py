import unittest

import numpy as np
from scipy.sparse import csr_matrix

from hybrid import cb_basis, match, project


class HybridTests(unittest.TestCase):
    def test_projected_blocks_match_direct_congruence(self):
        rng = np.random.default_rng(21)
        b, p, h = np.arange(3), np.arange(3, 8), np.arange(8, 18)
        matrices = []
        for _ in range(2):
            a = np.eye(18)
            for region in (np.r_[b, p], np.r_[b, h]):
                x = rng.normal(size=(len(region), len(region)))
                a[np.ix_(region, region)] += x.T @ x
            matrices.append(csr_matrix(a))
        k, m = matrices
        psi, phi, lam = cb_basis(k, m, h, b, 4)
        P = rng.normal(size=(5, 2))
        T = np.zeros((18, 9))
        T[b, :3], T[p, 3:5], T[h, :3], T[h, 5:] = np.eye(3), P, psi, phi
        for a, roots in [(k, lam), (m, None)]:
            reduced = project(a, b, p, h, P, psi, phi, roots)
            np.testing.assert_allclose(reduced, T.T @ (a @ T), atol=1e-11)

    def test_repeated_pair_and_sign_change(self):
        hz = np.array([2., 2., 5.])
        cross = np.array([[.6, -.8, 0], [.8, .6, 0], [0, 0, -1]])
        idx, rotation, score = match(hz, hz, cross)
        np.testing.assert_allclose(cross[:, idx] @ rotation, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(score, 1.)
