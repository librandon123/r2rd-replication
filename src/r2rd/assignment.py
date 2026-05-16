"""Label assignment between old and new regimes.

Implements the integer program from R2-RD Section 3.3, formulated as a
linear assignment problem and solved with the Hungarian algorithm.

The cost between two Gaussian regimes is a weighted combination of:
    - Squared Euclidean distance between means
    - Frobenius distance between covariances

When |J| > |I| (new fit has more regimes), we pad the cost matrix so the
unassigned new regime is identified as "emerging".
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class AssignmentResult:
    """Output of label assignment."""
    assignment: dict[int, int]  # old_idx -> new_idx (every old regime gets matched)
    unassigned_new: list[int]  # new indices that didn't get an old label (emerging candidates)
    total_cost: float  # normalized: divided by |I|
    cost_matrix: np.ndarray


def gaussian_cost_matrix(
    means_old: np.ndarray,
    covars_old: np.ndarray,
    means_new: np.ndarray,
    covars_new: np.ndarray,
    alpha: float = 0.5,
    normalize: bool = True,
) -> np.ndarray:
    """Pairwise cost between old and new Gaussian regimes.

    Parameters
    ----------
    means_old, means_new : (|I|, D), (|J|, D)
    covars_old, covars_new : (|I|, D, D), (|J|, D, D)
    alpha : float in [0, 1]
        Weight on mean term; 1-alpha on covariance term.
    normalize : bool
        If True, normalize each term by its dimension so alpha is interpretable
        regardless of D.

    Returns
    -------
    C : (|I|, |J|) cost matrix.
    """
    I, D = means_old.shape
    J = means_new.shape[0]

    # Squared Euclidean distance between means
    diff = means_old[:, None, :] - means_new[None, :, :]
    mean_cost = np.sum(diff ** 2, axis=-1)
    if normalize:
        mean_cost = mean_cost / D

    # Frobenius distance between covariances
    cov_cost = np.zeros((I, J))
    for i in range(I):
        for j in range(J):
            cov_cost[i, j] = np.linalg.norm(covars_old[i] - covars_new[j], ord="fro")
    if normalize:
        cov_cost = cov_cost / D

    return alpha * mean_cost + (1 - alpha) * cov_cost


def solve_assignment(cost_matrix: np.ndarray) -> AssignmentResult:
    """Solve the linear assignment problem.

    Handles the case |I| != |J| by Hungarian algorithm's built-in rectangular support:
        - If |I| <= |J|: every old regime gets assigned, some new regimes are unassigned.
        - If |I| > |J|: not used in R2-RD's threshold policy (we only test K and K+1).

    Returns the assignment, list of unassigned new indices, and normalized total cost.
    """
    I, J = cost_matrix.shape
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    assignment = {int(i): int(j) for i, j in zip(row_ind, col_ind)}
    assigned_new = set(assignment.values())
    unassigned_new = [j for j in range(J) if j not in assigned_new]

    total = cost_matrix[row_ind, col_ind].sum() / I

    return AssignmentResult(
        assignment=assignment,
        unassigned_new=unassigned_new,
        total_cost=float(total),
        cost_matrix=cost_matrix,
    )


def assign_labels(
    old_means: np.ndarray,
    old_covars: np.ndarray,
    new_means: np.ndarray,
    new_covars: np.ndarray,
    alpha: float = 0.5,
) -> AssignmentResult:
    """Convenience wrapper: cost matrix + assignment in one call."""
    C = gaussian_cost_matrix(old_means, old_covars, new_means, new_covars, alpha=alpha)
    return solve_assignment(C)
