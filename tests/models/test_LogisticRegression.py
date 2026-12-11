import numpy as np
from unittest import TestCase, skipIf

from diffprivlib.models.logistic_regression import LogisticRegression
from diffprivlib.models.multiclass import OneVsRestClassifier
from diffprivlib.utils import PrivacyLeakWarning, DiffprivlibCompatibilityWarning, BudgetError
from sklearn import __version__ as sklearn_version
from sklearn.multiclass import OneVsRestClassifier as skOneVsRestClassifier


class TestLogisticRegression(TestCase):
    def test_not_none(self):
        self.assertIsNotNone(LogisticRegression)

    def test_bad_params(self):
        X = [[1]]
        y = [0]

        with self.assertRaises(ValueError):
            LogisticRegression(data_norm=1, C=-1).fit(X, y)

        with self.assertRaises(ValueError):
            LogisticRegression(data_norm=1, max_iter=-1).fit(X, y)

        with self.assertRaises(ValueError):
            LogisticRegression(data_norm=1, max_iter="100").fit(X, y)

        with self.assertRaises(ValueError):
            LogisticRegression(data_norm=1, tol=-1).fit(X, y)

        with self.assertRaises(ValueError):
            LogisticRegression(data_norm=1, tol="1").fit(X, y)

    def test_one_class(self):
        X = [[1]]
        y = [0]

        with self.assertRaises(ValueError):
            LogisticRegression(data_norm=1, classes=[0])

        clf = LogisticRegression(data_norm=1)
        with self.assertWarns(PrivacyLeakWarning):
            self.assertRaises(ValueError, clf.fit, X, y)

    def test_no_params(self):
        clf = LogisticRegression(classes=[0, 1])

        X = np.array(
            [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75,
             5.00, 5.50])
        y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1])
        X = X[:, np.newaxis]

        with self.assertWarns(PrivacyLeakWarning):
            clf.fit(X, y)

    def test_smaller_norm_than_data(self):
        X = np.array(
            [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75,
             5.00, 5.50])
        y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1])
        X = X[:, np.newaxis]

        clf = LogisticRegression(data_norm=1.0, classes=[0, 1], random_state=0)

        self.assertIsNotNone(clf.fit(X, y))

    def test_sample_weight_warning(self):
        X = np.array(
            [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75,
             5.00, 5.50])
        y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1])
        X = X[:, np.newaxis]

        clf = LogisticRegression(data_norm=5.5, classes=[0, 1])

        with self.assertWarns(DiffprivlibCompatibilityWarning):
            clf.fit(X, y, sample_weight=np.ones_like(y))

    def test_warm_start(self):
        X = np.array(
            [0.50, 0.75, 1.00])
        y = np.array([0, 1, 2])
        X = X[:, np.newaxis]

        clf = OneVsRestClassifier(LogisticRegression(data_norm=1.0, warm_start=True), classes=[0, 1, 2])
        clf.fit(X, y)
        self.assertIsNotNone(clf.fit(X, y))

    def test_trinomial(self):
        X = np.array(
            [0.50, 0.75, 1.00])
        y = np.array([0, 1, 2])
        X = X[:, np.newaxis]

        clf = OneVsRestClassifier(LogisticRegression(data_norm=1.0), classes=[0, 1, 2])

        self.assertIsNotNone(clf.fit(X, y))

    def test_non_binary(self):
        X = np.array(
            [0.25, 0.50, 0.75, 1.00])
        y = np.array([0, 1, 2, 2])
        X = X[:, np.newaxis]

        clf = LogisticRegression(data_norm=1.0)

        with self.assertWarns(PrivacyLeakWarning):
            self.assertRaises(ValueError, clf.fit, X, y)

        clf = LogisticRegression(data_norm=1.0, classes=[0, 1, 2])
        self.assertRaises(ValueError, clf.fit, X, y)

    def test_quadnomial(self):
        X = np.array(
            [0.25, 0.50, 0.75, 1.00])
        y = np.array([0, 1, 2, 3])
        X = X[:, np.newaxis]

        clf = OneVsRestClassifier(LogisticRegression(data_norm=1.0), classes=[0, 1, 2, 3])

        self.assertIsNotNone(clf.fit(X, y))

    def test_multi_dim_y(self):
        X = np.array(
            [0.25, 0.50, 0.75, 1.00])
        y = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
        X = X[:, np.newaxis]

        clf = LogisticRegression(data_norm=1.0)

        self.assertRaises(ValueError, clf.fit, X, y)

    def test_solver_warning(self):
        with self.assertWarns(DiffprivlibCompatibilityWarning):
            LogisticRegression(solver="newton-cg")

    def test_classes_list(self):
        X = [[1]]
        y = [0]

        clf = LogisticRegression(epsilon=10, data_norm=5, classes=[0, 1], random_state=1)
        clf.fit(X, y)
        self.assertIsNotNone(clf.predict_proba(X))

    def test_different_results(self):
        from sklearn import datasets
        from sklearn import linear_model
        from sklearn.model_selection import train_test_split

        rng = np.random.RandomState(0)

        dataset = datasets.load_iris()
        X_train, X_test, y_train, y_test = train_test_split(dataset.data, dataset.target, test_size=0.2,
                                                            random_state=rng)

        clf = OneVsRestClassifier(LogisticRegression(data_norm=12, random_state=rng), classes=[0, 1, 2])
        clf.fit(X_train, y_train)

        predict1 = clf.predict(X_test)

        clf = OneVsRestClassifier(LogisticRegression(data_norm=12, random_state=rng), classes=[0, 1, 2])
        clf.fit(X_train, y_train)

        predict2 = clf.predict(X_test)

        clf = skOneVsRestClassifier(linear_model.LogisticRegression(solver="lbfgs", random_state=rng))
        clf.fit(X_train, y_train)

        predict3 = clf.predict(X_test)

        self.assertTrue(np.any(predict1 != predict2) or np.any(predict1 != predict3))

    @skipIf(sklearn_version < "1.4", "The penalty was scaled incorrectly in previous versions (Scikit-Learn GH 26721)")
    def test_same_results(self):
        from sklearn import datasets
        from sklearn.model_selection import train_test_split
        from sklearn import linear_model

        dataset = datasets.load_iris()
        X_train, X_test, y_train, y_test = train_test_split(dataset.data, dataset.target, test_size=0.2)

        clf = OneVsRestClassifier(LogisticRegression(data_norm=12), epsilon=float("inf"), classes=[0, 1, 2])
        clf.fit(X_train, y_train)

        predict1 = clf.predict(X_test)

        clf = skOneVsRestClassifier(linear_model.LogisticRegression(solver="lbfgs"))
        clf.fit(X_train, y_train)

        predict2 = clf.predict(X_test)

        self.assertTrue(np.all(predict1 == predict2), f"{predict1=}, {predict2=}")

    def test_l2_penalty(self):
        # Without noise, the coefficients must match scikit-learn for any strength of the L2 penalty
        from sklearn import linear_model

        rng = np.random.RandomState(0)
        X = rng.normal(size=(200, 2))
        y = (X[:, 0] + 0.5 * rng.normal(size=200) > 0).astype(int)

        for C in (0.01, 1.0):
            clf = LogisticRegression(epsilon=float("inf"), data_norm=10, classes=[0, 1], C=C, tol=1e-8).fit(X, y)
            sk_clf = linear_model.LogisticRegression(C=C, tol=1e-8).fit(X, y)

            np.testing.assert_allclose(clf.coef_, sk_clf.coef_, atol=1e-3)
            np.testing.assert_allclose(clf.intercept_, sk_clf.intercept_, atol=1e-3)

    def test_simple(self):
        X = np.array(
            [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75,
             5.00, 5.50] * 3)
        y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1] * 3)
        X = X[:, np.newaxis]
        X -= 3.0
        X /= 2.5

        clf = LogisticRegression(epsilon=2, data_norm=1.0, random_state=1, classes=[0, 1])
        clf.fit(X, y)

        self.assertIsNotNone(clf)
        self.assertFalse(clf.predict(np.array([(0.5 - 3) / 2.5]).reshape(-1, 1)))
        self.assertTrue(clf.predict(np.array([(5.5 - 3) / 2.5]).reshape(-1, 1)))

    def test_random_state(self):
        X = np.array(
            [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75,
             5.00, 5.50] * 3)
        y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1] * 3)
        X = X[:, np.newaxis]
        X -= 3.0
        X /= 2.5

        clf0 = LogisticRegression(epsilon=2, data_norm=1.0, random_state=0, classes=[0, 1])
        clf1 = LogisticRegression(epsilon=2, data_norm=1.0, random_state=1, classes=[0, 1])
        clf0.fit(X, y)
        clf1.fit(X, y)
        self.assertFalse(np.any(clf0.coef_ == clf1.coef_))
        self.assertFalse(np.any(clf0.intercept_ == clf1.intercept_))

        clf1 = LogisticRegression(epsilon=2, data_norm=1.0, random_state=0, classes=[0, 1])
        clf1.fit(X, y)
        self.assertTrue(np.all(clf0.coef_ == clf1.coef_))
        self.assertTrue(np.all(clf0.intercept_ == clf1.intercept_))

    def test_accountant(self):
        from diffprivlib.accountant import BudgetAccountant
        acc = BudgetAccountant()

        X = np.array(
            [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25, 3.50, 4.00, 4.25, 4.50, 4.75,
             5.00, 5.50])
        y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1])
        X = X[:, np.newaxis]
        X -= 3.0
        X /= 2.5

        clf = LogisticRegression(epsilon=2, data_norm=1.0, accountant=acc, classes=[0, 1], random_state=0)
        clf.fit(X, y)
        self.assertEqual((2, 0), acc.total())

        with BudgetAccountant(3, 0) as acc2:
            clf = LogisticRegression(epsilon=2, data_norm=1.0, classes=[0, 1], random_state=0)
            clf.fit(X, y)
            self.assertEqual((2, 0), acc2.total())

            with self.assertRaises(BudgetError):
                clf.fit(X, y)
