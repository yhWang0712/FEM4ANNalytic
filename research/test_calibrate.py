import unittest

import numpy as np

from research.calibrate import INITIAL, training_problem


class CalibrationTest(unittest.TestCase):
    def test_joint_residual_derivative(self):
        rng = np.random.default_rng(42)
        basis, _ = np.linalg.qr(rng.normal(size=(192, 192)))
        values = np.arange(1., 193.)
        system = dict(K0=(basis*values) @ basis.T, M=np.eye(192),
                      right=np.arange(96, 192), springs=rng.uniform(.1, .3, 96),
                      cross=basis[:, :20].T, hz=np.sqrt(values[:20])/(2*np.pi))
        x = np.log(INITIAL)
        evaluate = training_problem([system], .001, [])
        residual, jac = evaluate(x)
        step = 1e-4
        numeric = np.column_stack([(evaluate(x+h)[0]-evaluate(x-h)[0])/(2*step)
                                   for h in step*np.eye(12)])
        np.testing.assert_allclose(jac, numeric, atol=1e-7, rtol=1e-4)
        warm, _ = training_problem([system], .001, [], warmup=True)(x)
        np.testing.assert_allclose(warm[:20], residual[:20])
        np.testing.assert_array_equal(warm[20:40], 0)
        self.assertGreater(np.linalg.norm(residual[20:40]), 0)
