"""Tests for pymare.core."""

import numpy as np
import pandas as pd
import pytest

from pymare import Dataset, meta_regression
from pymare.datasets import michael2013
from pymare.effectsize import compute_measure
from pymare.estimators import DerSimonianLaird, Hedges, WeightedLeastSquares


def test_dataset_init(variables):
    """Test Dataset creation from numpy arrays."""
    dataset = Dataset(*variables, X_names=["bork"])

    n = len(variables[0])
    assert dataset.X.shape == (n, 2)
    assert dataset.X_names == ["intercept", "bork"]

    dataset = Dataset(*variables, X_names=["bork"], add_intercept=False)
    assert dataset.X.shape == (n, 1)
    assert dataset.X_names == ["bork"]

    df = dataset.to_df()
    assert isinstance(df, pd.DataFrame)


def test_dataset_init_2D():
    """Test Dataset creation from 2D numpy arrays."""
    n_studies, n_tests = 100, 10
    y = np.random.random((n_studies, n_tests))
    v = np.random.random((n_studies, n_tests))
    n = np.random.random((n_studies, n_tests))
    X = np.random.random((n_studies, 2))
    X_names = ["X1", "X2"]
    dataset = Dataset(y=y, v=v, n=n, X=X, X_names=X_names)

    assert dataset.y.shape == (n_studies, n_tests)
    assert dataset.X.shape == (n_studies, 3)
    assert dataset.X_names == ["intercept", "X1", "X2"]

    df = dataset.to_df()
    assert isinstance(df, pd.DataFrame)


def test_dataset_init_from_df(variables):
    """Test Dataset creation from a DataFrame."""
    df = pd.DataFrame(
        {
            "y": [2, 4, 6],
            "v_alt": [100, 100, 100],
            "sample_size": [10, 20, 30],
            "X1": [5, 2, 1],
            "X7": [9, 8, 7],
        }
    )
    dataset = Dataset(v="v_alt", X=["X1", "X7"], n="sample_size", data=df)
    assert dataset.X.shape == (3, 3)
    assert dataset.X_names == ["intercept", "X1", "X7"]
    assert np.array_equal(dataset.y, np.array([[2, 4, 6]]).T)
    assert np.array_equal(dataset.v, np.array([[100, 100, 100]]).T)
    assert np.array_equal(dataset.n, np.array([[10, 20, 30]]).T)

    df2 = dataset.to_df()
    assert isinstance(df2, pd.DataFrame)

    # y is undefined
    df = pd.DataFrame({"v": [100, 100, 100], "X": [5, 2, 1], "n": [10, 20, 30]})
    with pytest.raises(KeyError):
        dataset = Dataset(data=df)

    # X is undefined
    df = pd.DataFrame({"y": [2, 4, 6], "v_alt": [100, 100, 100], "n": [10, 20, 30]})
    dataset = Dataset(v="v_alt", data=df)
    assert dataset.X.shape == (3, 1)
    assert dataset.X_names == ["intercept"]
    assert np.array_equal(dataset.y, np.array([[2, 4, 6]]).T)
    assert np.array_equal(dataset.v, np.array([[100, 100, 100]]).T)

    # X is undefined, but add_intercept is False
    df = pd.DataFrame({"y": [2, 4, 6], "v_alt": [100, 100, 100], "n": [10, 20, 30]})
    with pytest.raises(ValueError):
        dataset = Dataset(v="v_alt", data=df, add_intercept=False)

    # v is undefined
    df = pd.DataFrame({"y": [2, 4, 6], "X": [5, 2, 1], "n": [10, 20, 30]})
    dataset = Dataset(data=df)
    assert dataset.X.shape == (3, 2)
    assert dataset.X_names == ["intercept", "X"]
    assert dataset.v is None
    assert np.array_equal(dataset.y, np.array([[2, 4, 6]]).T)

    # v is undefined
    df = pd.DataFrame({"y": [2, 4, 6], "X": [5, 2, 1], "v": [10, 20, 30]})
    dataset = Dataset(data=df)
    assert dataset.X.shape == (3, 2)
    assert dataset.X_names == ["intercept", "X"]
    assert dataset.n is None
    assert np.array_equal(dataset.y, np.array([[2, 4, 6]]).T)


def test_meta_regression_1(variables):
    """Test meta_regression function."""
    results = meta_regression(*variables, X_names=["my_cov"], method="REML")
    beta, tau2 = results.fe_params, results.tau2
    assert np.allclose(beta.ravel(), [-0.1066, 0.7700], atol=1e-4)
    assert np.allclose(tau2, 10.9499, atol=1e-4)
    df = results.to_df()
    assert set(df["name"]) == {"my_cov", "intercept"}


def test_meta_regression_2(dataset_n):
    """Test meta_regression function."""
    y, n = dataset_n.y, dataset_n.n
    df = meta_regression(y=y, n=n).to_df()
    assert df.shape == (1, 8)


# -----------------------------------------------------------------------------
# Dependent estimates: group labels
# -----------------------------------------------------------------------------


def test_dataset_rejects_invalid_group_labels():
    """One label per observation, and only one dimension of them."""
    with pytest.raises(ValueError, match="one group label per observation"):
        Dataset(y=np.arange(6.0), v=np.ones(6), g=np.tile(np.arange(3), (6, 1))[:, :2])

    with pytest.raises(ValueError, match="same number of rows"):
        Dataset(y=[1.0, 2.0, 3.0], v=[1.0, 1.0, 1.0], g=[0, 1])

    # fit() takes arrays directly, with no Dataset to check them. Validating the
    # count against the labels themselves made the check vacuous, and the fit
    # then failed on a boolean-index IndexError instead.
    with pytest.raises(ValueError, match="one label per observation"):
        Hedges(weight_scheme="collapse").fit(
            y=np.zeros((9, 1)),
            v=np.full((9, 1), 0.1),
            X=np.c_[np.ones(9), np.repeat([1.0, 2.0, 3.0], 3)],
            g=np.repeat([0, 1], 3),
        )


def test_dataset_group_labels_round_trip_through_a_dataframe():
    """Labels survive to_df, repeated once per parallel dataset, and come back."""
    groups = np.array([0, 0, 1, 1])
    parallel = Dataset(y=np.arange(8.0).reshape(4, 2), v=np.ones((4, 2)), g=groups).to_df()
    assert parallel["g"].tolist() == np.tile(groups, 2).tolist()

    frame = Dataset(y=np.arange(4.0), v=np.ones(4), g=groups).to_df()
    assert "g" in frame.columns
    assert Dataset(data=frame).g.ravel().tolist() == groups.tolist()

    # `g or "g"` called bool() on the array and raised.
    without_labels = pd.DataFrame({"y": np.arange(4.0), "v": np.ones(4)})
    assert np.array_equal(np.ravel(Dataset(data=without_labels, g=groups).g), groups)


def test_group_labels_flow_through_dataset_and_meta_regression(dependent_data):
    """Groups must reach the estimator through both the object and functional APIs."""
    y, v, X, groups = dependent_data(np.random.RandomState(0), n_datasets=1)
    n_groups = np.unique(groups).size

    dataset = Dataset(y=y, v=v, X=X, g=groups, add_intercept=False)
    assert dataset.g.shape == (y.shape[0], 1)
    assert WeightedLeastSquares().fit_dataset(dataset).n_groups_ == n_groups

    results = meta_regression(y=y, v=v, X=X, add_intercept=False, method="WLS", g=groups)
    assert results.estimator.n_groups_ == n_groups


def test_dataset_exports_a_shared_sample_size_column():
    """One column of n serves every parallel dataset, so to_df must not index it."""
    dataset = Dataset(y=np.arange(8.0).reshape(4, 2), n=np.full((4, 1), 10.0))

    frame = dataset.to_df()

    assert frame["n"].tolist() == [10.0] * 8
    assert frame["set"].tolist() == [0] * 4 + [1] * 4


# -----------------------------------------------------------------------------
# Study identifiers
# -----------------------------------------------------------------------------


def test_dataset_default_study_ids(variables):
    """Dataset defaults to a 0-based integer index when id is not supplied."""
    dataset = Dataset(*variables, X_names=["bork"])
    n_obs = len(variables[0])

    assert dataset.id.shape == (n_obs, 1)
    assert np.array_equal(dataset.id, np.arange(n_obs)[:, None])
    assert dataset.to_df()["id"].tolist() == list(range(n_obs))


def test_dataset_custom_study_ids_and_dataframe_extraction():
    """Study ids accept arrays/lists or DataFrame column names and survive round-trips."""
    ids = np.array(["Smith_2020", "Jones_2021", "Lee_2022", "Patel_2023"])
    dataset = Dataset(y=np.arange(4.0), v=np.ones(4), id=ids)
    assert dataset.id.shape == (4, 1)
    assert dataset.id[:, 0].tolist() == ids.tolist()

    # Round-trip through to_df() for both 1D and parallel 2D datasets.
    frame = dataset.to_df()
    assert "id" in frame.columns
    assert frame["id"].tolist() == ids.tolist()
    assert Dataset(data=frame).id[:, 0].tolist() == ids.tolist()

    parallel = Dataset(y=np.arange(8.0).reshape(4, 2), v=np.ones((4, 2)), id=ids).to_df()
    assert parallel["id"].tolist() == np.tile(ids, 2).tolist()

    # Explicit array passed alongside a DataFrame without an "id" column.
    without_ids = pd.DataFrame({"y": np.arange(4.0), "v": np.ones(4)})
    assert Dataset(data=without_ids).id[:, 0].tolist() == [0, 1, 2, 3]
    assert Dataset(data=without_ids, id=ids).id[:, 0].tolist() == ids.tolist()

    # Column name extraction from a DataFrame (including real-world michael2013 data).
    df_michael, _ = michael2013()
    ds_michael = Dataset(y="yi", v="vi", id="Study", data=df_michael)
    assert ds_michael.id.shape == (len(df_michael), 1)
    assert ds_michael.id[:, 0].tolist() == df_michael["Study"].tolist()
    results = DerSimonianLaird().fit_dataset(ds_michael).summary()
    assert results.dataset.id[:, 0].tolist() == df_michael["Study"].tolist()

    # Missing column name in DataFrame raises KeyError consistently with y/v/n/g.
    with pytest.raises(KeyError):
        Dataset(data=without_ids, id="nonexistent_col")


def test_dataset_rejects_invalid_study_ids():
    """One identifier per observation, with shape (K,) or (K, 1)."""
    with pytest.raises(ValueError, match="one identifier per observation"):
        Dataset(y=np.arange(4.0), v=np.ones(4), id="single_scalar")

    with pytest.raises(ValueError, match="one identifier per observation"):
        Dataset(y=np.arange(6.0), v=np.ones(6), id=np.zeros((6, 2)))

    with pytest.raises(ValueError, match="same number of rows"):
        Dataset(y=[1.0, 2.0, 3.0], v=[1.0, 1.0, 1.0], id=["s1", "s2"])


def test_study_ids_flow_through_meta_regression_and_compute_measure():
    """Study ids propagate through meta_regression and compute_measure."""
    ids = ["study_a", "study_b", "study_c", "study_d"]
    y = np.array([0.2, 0.5, -0.1, 0.3])
    v = np.array([0.04, 0.05, 0.06, 0.03])

    results = meta_regression(y=y, v=v, method="DL", id=ids)
    assert results.dataset.id[:, 0].tolist() == ids

    df = pd.DataFrame({"yi": y, "vi": v, "study_label": ids})
    results_df = meta_regression(y="yi", v="vi", data=df, method="DL", id="study_label")
    assert results_df.dataset.id[:, 0].tolist() == ids

    dset = compute_measure(
        "RM",
        m=np.array([1.0, 2.0, 3.0]),
        sd=np.array([0.5, 0.5, 0.5]),
        n=np.array([20, 25, 30]),
        return_type="dataset",
        id=["exp1", "exp2", "exp3"],
    )
    assert dset.id[:, 0].tolist() == ["exp1", "exp2", "exp3"]
