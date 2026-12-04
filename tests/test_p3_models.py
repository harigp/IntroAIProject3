"""Tests for the PyTorch models and the Q2 helper metrics."""
import unittest

import numpy as np

from project3.analysis.q2_regression import weighted_metrics
from project3.models import GridCNN, MLPRegressor, predict, train_regressor


class ModelTests(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual(predict(MLPRegressor(13), np.zeros((5, 13), np.float32)).shape, (5,))
        self.assertEqual(predict(GridCNN(), np.zeros((2, 3, 41, 41), np.float32)).shape, (2,))

    def test_mlp_learns_linear_target(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(3000, 4)).astype(np.float32)
        y = 50 + 10 * X[:, 0] - 5 * X[:, 1]
        net = MLPRegressor(4)
        hist = train_regressor(net, X[:2500], y[:2500], X[2500:], y[2500:], y_scale=float(y.std()),
                               max_epochs=40, patience=5)
        self.assertLess(min(hist["val_mse"]), 0.05 * y.var())
        self.assertEqual(hist["best_epoch"], int(np.argmin(hist["val_mse"]) + 1))

    def test_weighted_metrics_equal_weights(self):
        y = np.array([1.0, 2.0, 4.0, 8.0])
        p = np.array([2.0, 2.0, 3.0, 9.0])
        m = weighted_metrics(y, p, np.ones(4))
        self.assertAlmostEqual(m["MAE"], 0.75)
        self.assertAlmostEqual(m["MSE"], 0.75)
        sst = ((y - y.mean()) ** 2).mean()
        self.assertAlmostEqual(m["R2"], 1 - 0.75 / sst)


if __name__ == "__main__":
    unittest.main()
