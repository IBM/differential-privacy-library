import numpy as np
from unittest import TestCase

from diffprivlib.accountant import BudgetAccountant
from diffprivlib.tools.histograms import histogram
from diffprivlib.utils import BudgetError, DiffprivlibCompatibilityWarning


class TestHistogram(TestCase):
    def test_no_params(self):
        a = np.array([1, 2, 3, 4, 5])
        with self.assertWarns(RuntimeWarning):
            res = histogram(a)
        self.assertIsNotNone(res)

    def test_no_range(self):
        a = np.array([1, 2, 3, 4, 5])
        with self.assertWarns(RuntimeWarning):
            res = histogram(a, epsilon=1)
        self.assertIsNotNone(res)

    def test_same_edges(self):
        a = np.array([1, 2, 3, 4, 5])
        _, edges = np.histogram(a, bins=3, range=(0, 10))
        _, dp_edges = histogram(a, epsilon=1, bins=3, range=(0, 10))
        self.assertTrue((edges == dp_edges).all())

    def test_different_result(self):
        a = np.array([1, 2, 3, 4, 5])
        hist, _ = np.histogram(a, bins=3, range=(0, 10))
        dp_hist, _ = histogram(a, epsilon=0.01, bins=3, range=(0, 10))

        # print("Non-private histogram: %s" % hist)
        # print("Private histogram: %s" % dp_hist)
        self.assertTrue((hist != dp_hist).any())

    def test_density(self):
        a = np.array([1, 2, 3, 4, 5])
        dp_hist, _ = histogram(a, epsilon=10, bins=3, range=(0, 10), density=True)

        self.assertAlmostEqual(dp_hist.sum(), 3 / 10)

    def test_density_with_wide_integer_bins(self):
        for dtype in (np.int8, np.int64):
            limits = np.iinfo(dtype)
            edges = np.array([limits.min, limits.max], dtype=dtype)
            density, returned_edges = histogram([0], epsilon=np.inf, bins=edges, range=(limits.min, limits.max),
                                                density=True)
            with self.subTest(dtype=dtype):
                self.assertAlmostEqual(density[0] * (int(limits.max) - int(limits.min)), 1.0)
                np.testing.assert_array_equal(returned_edges, edges)

    def test_density_with_adjacent_large_integer_edges(self):
        start = 2 ** 60
        density, _ = histogram([start, start + 2], epsilon=np.inf, bins=[start, start + 1, start + 3],
                               range=(start, start + 3), density=True)
        np.testing.assert_allclose(density, [0.5, 0.25])

    def test_accountant(self):
        acc = BudgetAccountant(1.5, 0)

        a = np.array([1, 2, 3, 4, 5])
        histogram(a, epsilon=1, bins=3, range=(0, 10), density=True, accountant=acc)
        self.assertEqual((1, 0), acc.total())

        with self.assertRaises(BudgetError):
            histogram(a, epsilon=1, bins=3, range=(0, 10), density=True, accountant=acc)

        with self.assertRaises(TypeError):
            histogram(a, epsilon=1, bins=3, range=(0, 10), density=True, accountant=[acc])

    def test_default_accountant(self):
        BudgetAccountant.pop_default()

        a = np.array([1, 2, 3, 4, 5])
        histogram(a, epsilon=1, bins=3, range=(0, 10), density=True)
        acc = BudgetAccountant.pop_default()
        self.assertEqual((1, 0), acc.total())

        histogram(a, epsilon=1, bins=3, range=(0, 10))
        acc2 = BudgetAccountant.pop_default()
        self.assertEqual((1, 0), acc.total())
        self.assertIsNot(acc, acc2)

    def test_weights_ignored(self):
        a = np.array([1, 2, 3, 4, 5])

        with self.assertWarns(DiffprivlibCompatibilityWarning):
            dp_hist, _ = histogram(a, epsilon=1, bins=3, range=(0, 10), weights=[1, 1, 1, 1, 1000], random_state=0)

        expected, _ = histogram(a, epsilon=1, bins=3, range=(0, 10), random_state=0)
        self.assertTrue((dp_hist == expected).all())
