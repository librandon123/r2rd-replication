"""Tests for the label assignment module."""

import numpy as np
import pytest
from r2rd.assignment import gaussian_cost_matrix, solve_assignment, assign_labels


def test_identity_assignment():
    """If new regimes are identical to old, the diagonal assignment should be optimal."""
    means = np.array([[0.0, 0.0], [3.0, 3.0], [-3.0, 3.0]])
    covars = np.array([np.eye(2), np.eye(2), np.eye(2)])
    result = assign_labels(means, covars, means, covars)
    assert result.assignment == {0: 0, 1: 1, 2: 2}
    assert result.total_cost == pytest.approx(0.0)


def test_permuted_assignment():
    """If new regimes are a permutation of old, assignment should recover the permutation."""
    means_old = np.array([[0.0, 0.0], [3.0, 3.0], [-3.0, 3.0]])
    covars_old = np.array([np.eye(2)] * 3)
    perm = [2, 0, 1]
    means_new = means_old[perm]
    covars_new = covars_old[perm]
    result = assign_labels(means_old, covars_old, means_new, covars_new)
    expected = {0: 1, 1: 2, 2: 0}
    assert result.assignment == expected
    assert result.total_cost == pytest.approx(0.0)


def test_emerging_regime():
    """If new fit has one extra regime far from old ones, it should be unassigned."""
    means_old = np.array([[0.0, 0.0], [3.0, 3.0]])
    covars_old = np.array([np.eye(2)] * 2)
    # New fit has two regimes matching old, plus one far away
    means_new = np.array([[0.0, 0.0], [3.0, 3.0], [-100.0, -100.0]])
    covars_new = np.array([np.eye(2)] * 3)
    result = assign_labels(means_old, covars_old, means_new, covars_new)
    assert result.assignment == {0: 0, 1: 1}
    assert result.unassigned_new == [2]


def test_cost_matrix_shape():
    means_old = np.random.randn(3, 5)
    covars_old = np.tile(np.eye(5), (3, 1, 1))
    means_new = np.random.randn(4, 5)
    covars_new = np.tile(np.eye(5), (4, 1, 1))
    C = gaussian_cost_matrix(means_old, covars_old, means_new, covars_new)
    assert C.shape == (3, 4)
    assert np.all(C >= 0)
