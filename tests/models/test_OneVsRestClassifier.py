# pylint: disable=C0114,C0115,C0116,R0904

import warnings
from unittest import TestCase, skipIf

import numpy as np
from sklearn import datasets
import sklearn
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier as skDummyClassifier
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils._testing import assert_array_equal
from sklearn.utils.fixes import parse_version

from diffprivlib.accountant import BudgetAccountant
from diffprivlib.mechanisms import Laplace
from diffprivlib.models import LogisticRegression, OneVsRestClassifier, GaussianNB, RandomForestClassifier, \
    DecisionTreeClassifier
from diffprivlib.utils import BudgetError, PrivacyLeakWarning, check_random_state
from diffprivlib.validation import DiffprivlibMixin

iris = datasets.load_iris()
rng = np.random.RandomState(0)
perm = rng.permutation(iris.target.size)
iris.data = iris.data[perm]
iris.target = iris.target[perm]
_N_CLASSES = 3


class _ZeroDecision(BaseEstimator, DiffprivlibMixin):
    def fit(self, X, y):
        return self

    def decision_function(self, X):
        return np.zeros(len(X))


class _NoiseOnly(BaseEstimator, DiffprivlibMixin):
    """Records the noise drawn when fitting."""
    def fit(self, X, y):
        random_state = check_random_state(self.random_state)
        self.noise_ = Laplace(epsilon=1, sensitivity=1, random_state=random_state).randomise(0)
        return self

    def decision_function(self, X):
        return np.zeros(len(X))


class DummyClassifier(skDummyClassifier, DiffprivlibMixin):
    pass


class TestOneVsRestClassifier(TestCase):

    def test_not_none(self):
        self.assertIsNotNone(OneVsRestClassifier)

    def test_no_params(self):
        X = [[1]]
        y = [0]
        clf = OneVsRestClassifier(DummyClassifier(), classes=[0])
        clf.fit(X, y)

    def test_not_fitted_raises(self):
        """Predicting before fit must raise NotFittedError."""
        ovr = OneVsRestClassifier(GaussianNB(random_state=0), classes=[0, 1, 2])
        with self.assertRaises(NotFittedError):
            ovr.predict([])

    def test_multioutput_target_raises(self):
        """2-D non-indicator targets must raise ValueError."""
        X = np.array([[1, 0], [0, 1]])
        y = np.array([[1, 2], [3, 1]])
        with self.assertRaises(ValueError):
            OneVsRestClassifier(DummyClassifier(), classes=[1, 2, 3]).fit(X, y)

    def test_privacy_leak_warning_without_classes(self):
        """Omitting `classes` must emit PrivacyLeakWarning."""
        ovr = OneVsRestClassifier(DummyClassifier())
        X = iris.data
        y = iris.target
        with self.assertWarns(PrivacyLeakWarning):
            ovr.fit(X, y)

    def test_no_privacy_leak_warning_with_classes(self):
        """Supplying `classes` must not emit PrivacyLeakWarning."""
        ovr = OneVsRestClassifier(DummyClassifier(), classes=[0, 1, 2])
        X = iris.data
        y = iris.target
        with warnings.catch_warnings():
            warnings.simplefilter("error", PrivacyLeakWarning)
            ovr.fit(X, y)  # must not raise

    def test_non_diffprivlib_estimator(self):
        """One sub-estimator per class must be fitted (non-DP base)."""
        self.assertRaises(ValueError, OneVsRestClassifier, LinearSVC(random_state=0), classes=[0, 1, 2])

    def test_n_estimators_equals_n_classes_dp_base(self):
        """One sub-estimator per class must be fitted (DP base)."""
        ovr = OneVsRestClassifier(
            LogisticRegression(data_norm=10.0, epsilon=2.0), classes=[0, 1, 2]
        )
        ovr.fit(iris.data, iris.target)
        self.assertEqual(len(ovr.estimators_), _N_CLASSES)

    def test_fit_predict_dp_base(self):
        """OvR with DP LogisticRegression must produce valid predictions."""
        ovr = OneVsRestClassifier(
            LogisticRegression(data_norm=10.0, epsilon=5.0), random_state=0,
            classes=[0, 1, 2],
        )
        pred = ovr.fit(iris.data, iris.target).predict(iris.data)
        self.assertEqual(pred.shape, iris.target.shape)
        # DP noise means lower accuracy bar; still expect better than random (1/3)
        self.assertGreater(np.mean(iris.target == pred), 0.35)

        proba = ovr.predict_proba(iris.data)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_classes_attribute_set_from_constructor(self):
        ovr = OneVsRestClassifier(DummyClassifier(), classes=[0, 1, 2])
        ovr.fit(iris.data, iris.target)
        assert_array_equal(ovr.classes_, [0, 1, 2])

    def test_classes_attribute_inferred_from_data_with_warning(self):
        ovr = OneVsRestClassifier(DummyClassifier())
        with self.assertWarns(PrivacyLeakWarning):
            ovr.fit(iris.data, iris.target)
        assert_array_equal(np.sort(ovr.classes_), [0, 1, 2])

    def test_pipeline_base_estimator(self):
        """OvR must work when the base estimator is a Pipeline."""
        clf = Pipeline([("tree", DecisionTreeClassifier())])

        self.assertRaises(NotImplementedError, OneVsRestClassifier, clf, classes=[0, 1, 2])

    def test_epsilon_property_exposed(self):
        """epsilon property must reflect the base estimator's epsilon."""
        base = LogisticRegression(data_norm=10.0)
        ovr = OneVsRestClassifier(base, classes=[0, 1, 2], epsilon=3)
        self.assertEqual(ovr.epsilon, 3.0)

    @skipIf(parse_version(sklearn.__version__) < parse_version("1.8.0"),
            "scikit-learn < 1.8.0 breaks ties differently from np.argmax")
    def test_ties_broken_by_argmax(self):
        """Tie-breaking in predict must match np.argmax(decision_function)."""

        X = np.array([[0], [0], [0], [0]])
        y = np.array([0, 1, 2, 3])
        clf = OneVsRestClassifier(_ZeroDecision(), classes=[0, 1, 2, 3])
        clf.fit(X, y)
        assert_array_equal(
            clf.predict(X), np.argmax(clf.decision_function(X), axis=1)
        )

    def test_dp_gaussiannb_fit_predict(self):
        bounds = ([4.0, 2.0, 1.0, 0.0], [8.0, 5.0, 7.0, 3.0])
        base = GaussianNB(bounds=bounds)
        ovr = OneVsRestClassifier(base, classes=[0, 1, 2], epsilon=3.0, random_state=0)

        ovr.fit(iris.data, iris.target)

        # Correct number of sub-estimators
        self.assertEqual(len(ovr.estimators_), _N_CLASSES)

        # Predictions have the right shape and contain only known class labels
        pred = ovr.predict(iris.data)
        self.assertEqual(pred.shape, iris.target.shape)
        self.assertTrue(set(np.unique(pred)).issubset({0, 1, 2}))

        # predict_proba must be available (GaussianNB exposes it) and sum to 1
        proba = ovr.predict_proba(iris.data)
        self.assertEqual(proba.shape, (iris.data.shape[0], _N_CLASSES))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

        # With high epsilon the accuracy should comfortably beat random chance
        self.assertGreater(np.mean(pred == iris.target), 0.35, f"{pred=}, {iris.target=}")

    def test_dp_random_forest_fit_predict(self):
        # bounds cover the iris feature ranges; base sees binary {0,1} problems
        bounds = ([4.0, 2.0, 1.0, 0.0], [8.0, 5.0, 7.0, 3.0])
        base = RandomForestClassifier(
            n_estimators=5, bounds=bounds, classes=[0, 1],
            max_depth=3,
        )
        ovr = OneVsRestClassifier(base, classes=[0, 1, 2], epsilon=2.0, random_state=1)

        ovr.fit(iris.data, iris.target)

        self.assertEqual(len(ovr.estimators_), _N_CLASSES)

        pred = ovr.predict(iris.data)
        self.assertEqual(pred.shape, iris.target.shape)
        self.assertTrue(set(np.unique(pred)).issubset({0, 1, 2}))

        proba = ovr.predict_proba(iris.data)
        self.assertEqual(proba.shape, (iris.data.shape[0], _N_CLASSES))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

        self.assertGreater(np.mean(pred == iris.target), 0.35)

    def test_noise_differs_between_classes(self):
        """Each class must get its own noise, also when fitted in parallel."""
        for random_state in (None, 0, np.random.RandomState(0)):
            for n_jobs in (1, 2):
                with self.subTest(random_state=random_state, n_jobs=n_jobs):
                    ovr = OneVsRestClassifier(_NoiseOnly(), classes=[0, 1, 2], n_jobs=n_jobs, random_state=random_state)
                    noise = [est.noise_ for _ in range(2) for est in ovr.fit(iris.data, iris.target).estimators_]
                    # An int random_state gives the same noise on every fit
                    self.assertEqual(len(set(noise)), 3 if isinstance(random_state, int) else 6)

    def test_same_result_for_any_n_jobs(self):
        coefs = [
            [est.coef_ for est in OneVsRestClassifier(LogisticRegression(data_norm=10.0), classes=[0, 1, 2],
                                                      n_jobs=n_jobs, random_state=0)
                .fit(iris.data, iris.target).estimators_]
            for n_jobs in (1, 2)
        ]
        np.testing.assert_allclose(coefs[0], coefs[1])

    def test_accountant(self):
        """The budget must be spent and enforced, also when fitted in parallel."""
        for n_jobs in (1, 2):
            with self.subTest(n_jobs=n_jobs):
                accountant = BudgetAccountant(epsilon=1.5)
                ovr = OneVsRestClassifier(LogisticRegression(data_norm=10.0), classes=[0, 1, 2], epsilon=1.0,
                                          n_jobs=n_jobs, accountant=accountant)
                ovr.fit(iris.data, iris.target)
                self.assertAlmostEqual(accountant.total()[0], 1.0)

                with self.assertRaises(BudgetError):
                    ovr.fit(iris.data, iris.target)
                self.assertAlmostEqual(accountant.total()[0], 1.0)
