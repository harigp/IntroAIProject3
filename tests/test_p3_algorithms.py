"""Hand-written ML algorithms checked on synthetic data with known answers."""
import math
import unittest

import numpy as np

from project3.algorithms.kmeans import KMeans, silhouette_score
from project3.algorithms.linreg import LinearRegression, closed_form
from project3.algorithms.logistic import LogisticRegression, sigmoid
from project3.algorithms.metrics import (classification_metrics, cohens_d, layout_bootstrap,
                                         regression_metrics, sign_test)
from project3.algorithms.pca import PCA


class TestPCA(unittest.TestCase):
    def test_finds_direction_of_greatest_variance(self):
        rng = np.random.default_rng(0)
        t = rng.normal(0, 5, 2000)                       # big spread along (1, 1)/sqrt 2
        X = np.stack([t, t], 1) / math.sqrt(2) + rng.normal(0, 0.3, (2000, 2)) + [3, -1]
        for method in ("eigh", "svd", "randomized"):
            p = PCA(2, method=method).fit(X)
            v = p.components_[0]
            self.assertAlmostEqual(abs(v @ np.array([1, 1]) / math.sqrt(2)), 1.0, places=3)
            self.assertGreater(p.explained_variance_ratio_[0], 0.99)
            self.assertAlmostEqual(p.explained_variance_ratio_.sum(), 1.0, places=6)

    def test_methods_agree_and_project(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(500, 30)) @ rng.normal(size=(30, 30))
        a = PCA(5, "eigh").fit(X)
        b = PCA(5, "svd").fit(X)
        c = PCA(5, "randomized", power_iters=6).fit(X)
        np.testing.assert_allclose(a.explained_variance_, b.explained_variance_, rtol=1e-8)
        np.testing.assert_allclose(a.explained_variance_, c.explained_variance_, rtol=1e-3)
        np.testing.assert_allclose(np.abs(a.components_ @ b.components_.T), np.eye(5), atol=1e-6)
        Z = a.transform(X)
        np.testing.assert_allclose(Z.mean(axis=0), 0, atol=1e-8)
        np.testing.assert_allclose(Z.var(axis=0, ddof=1), a.explained_variance_, rtol=1e-8)


class TestKMeans(unittest.TestCase):
    def test_two_separated_groups(self):
        rng = np.random.default_rng(0)
        A = rng.normal([0, 0], 0.5, (200, 2))
        B = rng.normal([10, 10], 0.5, (200, 2))
        X = np.vstack([A, B])
        km = KMeans(2, n_init=5, seed=1).fit(X)
        self.assertEqual(len(set(km.labels_[:200])), 1)
        self.assertEqual(len(set(km.labels_[200:])), 1)
        self.assertNotEqual(km.labels_[0], km.labels_[-1])
        centres = sorted(km.centres_.tolist())
        np.testing.assert_allclose(centres, [[0, 0], [10, 10]], atol=0.2)
        self.assertGreater(silhouette_score(X, km.labels_), 0.9)

    def test_inertia_decreases_with_k(self):
        X = np.random.default_rng(2).normal(size=(300, 3))
        inertias = [KMeans(k, n_init=3).fit(X).inertia_ for k in (1, 2, 3, 4)]
        self.assertTrue(all(a > b for a, b in zip(inertias, inertias[1:])))

    def test_silhouette_matches_definition(self):
        X = np.array([[0.0], [1.0], [5.0], [6.0]])
        labels = np.array([0, 0, 1, 1])
        # point 0: a = 1, b = (5 + 6)/2 = 5.5 -> s = 4.5/5.5, etc.
        s = [(5.5 - 1) / 5.5, (4.5 - 1) / 4.5, (4.5 - 1) / 4.5, (5.5 - 1) / 5.5]
        self.assertAlmostEqual(silhouette_score(X, labels), float(np.mean(s)), places=10)


class TestLogistic(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(50, 3)), rng.integers(0, 2, 50).astype(float)
        m = LogisticRegression(l2=0.1)
        u = m._weights(y)
        w, b = rng.normal(size=3), 0.3
        _, gw, gb = m.loss_and_grad(X, y, u, w, b)
        h = 1e-6
        for j in range(3):
            e = np.zeros(3)
            e[j] = h
            num = (m.loss_and_grad(X, y, u, w + e, b)[0] - m.loss_and_grad(X, y, u, w - e, b)[0]) / (2 * h)
            self.assertAlmostEqual(gw[j], num, places=6)
        num_b = (m.loss_and_grad(X, y, u, w, b + h)[0] - m.loss_and_grad(X, y, u, w, b - h)[0]) / (2 * h)
        self.assertAlmostEqual(gb, num_b, places=6)

    def test_separable_data(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(400, 2))
        y = (X[:, 0] + 2 * X[:, 1] > 0).astype(int)
        m = LogisticRegression(lr=0.5, epochs=500).fit(X, y)
        self.assertGreater((m.predict(X) == y).mean(), 0.97)
        self.assertLess(m.history["train_loss"][-1], m.history["train_loss"][0])

    def test_sigmoid_stable(self):
        z = np.array([-1000.0, 0.0, 1000.0])
        np.testing.assert_allclose(sigmoid(z), [0.0, 0.5, 1.0])


class TestLinearRegression(unittest.TestCase):
    def test_learns_y_equals_3x_plus_2(self):
        x = np.linspace(-2, 2, 200)[:, None]
        m = LinearRegression(lr=0.1, epochs=3000).fit(x, 3 * x[:, 0] + 2)
        self.assertAlmostEqual(m.w[0], 3.0, places=4)
        self.assertAlmostEqual(m.b, 2.0, places=4)

    def test_matches_closed_form_with_l2(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(300, 4))
        y = X @ [1.0, -2.0, 0.5, 0.0] + 4 + rng.normal(0, 0.1, 300)
        w, b = closed_form(X, y, l2=0.05)
        m = LinearRegression(lr=0.1, epochs=5000, l2=0.05).fit(X, y)
        np.testing.assert_allclose(m.w, w, atol=1e-6)
        self.assertAlmostEqual(m.b, b, places=6)


class TestMetrics(unittest.TestCase):
    def test_classification(self):
        m = classification_metrics([1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0])
        self.assertEqual((m["TP"], m["FN"], m["FP"], m["TN"]), (2, 1, 1, 4))
        self.assertAlmostEqual(m["accuracy"], 6 / 8)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3)
        self.assertAlmostEqual(m["balanced_accuracy"], (2 / 3 + 4 / 5) / 2)
        self.assertAlmostEqual(m["f1"], 2 / 3)
        self.assertAlmostEqual(classification_metrics([0, 0, 1], [0, 0, 0])["balanced_accuracy"], 0.5)

    def test_regression(self):
        r = regression_metrics([1, 2, 3, 4], [1, 2, 3, 8])
        self.assertAlmostEqual(r["MAE"], 1.0)
        self.assertAlmostEqual(r["MSE"], 4.0)
        self.assertAlmostEqual(r["RMSE"], 2.0)
        self.assertAlmostEqual(r["R2"], 1 - 16 / 5)
        self.assertAlmostEqual(regression_metrics([1, 2, 3], [2, 2, 2])["R2"], 0.0)

    def test_sign_test_and_bootstrap(self):
        self.assertAlmostEqual(sign_test(5, 5), 1.0)
        self.assertAlmostEqual(sign_test(0, 10), 2 / 1024)
        v = np.r_[np.full(50, 1.0), np.full(50, 3.0)]
        g = np.repeat(np.arange(10), 10)
        est, lo, hi = layout_bootstrap(v, g, B=2000)
        self.assertAlmostEqual(est, 2.0)
        self.assertLess(lo, 2.0)
        self.assertGreater(hi, 2.0)
        self.assertAlmostEqual(cohens_d([1, 2, 3], [1, 2, 3]), 0.0)


if __name__ == "__main__":
    unittest.main()
