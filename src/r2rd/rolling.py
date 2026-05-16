"""Rolling retraining loop with temporal ensemble and threshold policy.

This is the core of R2-RD. At each refit time tau:
    1. Fit two candidate HMMs on data up to tau: one with K regimes, one with K+1
    2. Both are initialized from the previous fit (temporal ensemble)
    3. Solve label assignment from old regimes to each candidate's regimes
    4. Compare normalized assignment costs c_0 (same K) and c_1 (K+1)
    5. Threshold policy: if c_0 > c_1 AND c_0 > c_bar, accept K+1
    6. Otherwise, keep the K-regime fit
    7. Relabel the chosen fit's regimes using the assignment
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import pandas as pd

from .hmm_fit import fit_hmm, HMMFit
from .assignment import assign_labels, AssignmentResult


@dataclass
class RegimeState:
    """A regime model at one point in time, with consistent labels."""
    date: pd.Timestamp
    fit: HMMFit
    K: int
    # Permutation: new_to_old[k] = canonical label for new regime k
    new_to_old: np.ndarray = field(default_factory=lambda: np.array([]))
    # Stored aligned parameters (already permuted to canonical label order)
    aligned_means: np.ndarray = field(default_factory=lambda: np.array([]))
    aligned_covars: np.ndarray = field(default_factory=lambda: np.array([]))


def initialize_new_regime(
    X_window: np.ndarray,
    current_fit: HMMFit,
    method: str = "worst_recent",
    recent_window: int = 24,
    bottom_pct: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize the (K+1)th regime's parameters.

    method = 'worst_recent': Find recent observations with lowest log-likelihood
        under the current K-state model. Initialize the new regime at their
        mean and covariance.
    method = 'worst_all': Same but across all observations, not just recent.
    method = 'random': Random observation as mean, global covariance.
    """
    if method == "random":
        idx = np.random.choice(X_window.shape[0])
        return X_window[idx].copy(), np.cov(X_window.T)

    # Per-observation log-likelihood under current model
    # Use posterior weighted emission log-prob:
    log_emit = current_fit.model._compute_log_likelihood(X_window)  # (T, K)
    posterior = current_fit.model.predict_proba(X_window)  # (T, K)
    per_obs_ll = np.sum(posterior * log_emit, axis=1)

    if method == "worst_recent":
        window = X_window[-recent_window:]
        recent_ll = per_obs_ll[-recent_window:]
        n_bottom = max(3, int(len(window) * bottom_pct))
        worst_idx = np.argsort(recent_ll)[:n_bottom]
        worst_obs = window[worst_idx]
    elif method == "worst_all":
        n_bottom = max(5, int(X_window.shape[0] * bottom_pct))
        worst_idx = np.argsort(per_obs_ll)[:n_bottom]
        worst_obs = X_window[worst_idx]
    else:
        raise ValueError(f"Unknown method: {method}")

    new_mean = worst_obs.mean(axis=0)
    # Use global covariance to avoid singular small-sample estimates
    new_covar = np.cov(X_window.T) * 0.5
    return new_mean, new_covar


def fit_with_temporal_init(
    X_window: np.ndarray,
    K_target: int,
    previous_state: RegimeState,
    n_iter: int = 200,
    tol: float = 1e-4,
    new_regime_method: str = "worst_recent",
) -> HMMFit:
    """Fit an HMM initialized from previous_state.

    If K_target == previous K, use previous parameters directly.
    If K_target == previous K + 1, initialize K from previous + 1 new regime.
    """
    K_prev = previous_state.K
    D = X_window.shape[1]

    if K_target == K_prev:
        init_means = previous_state.aligned_means.copy()
        init_covars = previous_state.aligned_covars.copy()
        init_transmat = previous_state.fit.transmat.copy()
        # Permute transmat to aligned label order
        perm = previous_state.new_to_old
        if len(perm) > 0:
            inv_perm = np.argsort(perm)
            init_transmat = init_transmat[np.ix_(inv_perm, inv_perm)]
        init_startprob = np.full(K_prev, 1 / K_prev)
    elif K_target == K_prev + 1:
        new_mean, new_covar = initialize_new_regime(
            X_window, previous_state.fit, method=new_regime_method
        )
        init_means = np.vstack([previous_state.aligned_means, new_mean[None, :]])
        init_covars = np.concatenate(
            [previous_state.aligned_covars, new_covar[None, :, :]], axis=0
        )
        # Expand transmat: equal probability of entering new regime
        K_new = K_prev + 1
        init_transmat = np.full((K_new, K_new), 1 / K_new)
        old_T = previous_state.fit.transmat
        # Mostly preserve old transmat, give small weight to new regime
        init_transmat[:K_prev, :K_prev] = old_T * 0.9
        init_transmat[:K_prev, K_prev] = 0.1
        init_transmat = init_transmat / init_transmat.sum(axis=1, keepdims=True)
        init_startprob = np.full(K_new, 1 / K_new)
    else:
        raise ValueError(f"K_target {K_target} not supported (prev K = {K_prev})")

    return fit_hmm(
        X_window,
        K=K_target,
        init_means=init_means,
        init_covars=init_covars,
        init_transmat=init_transmat,
        init_startprob=init_startprob,
        n_iter=n_iter,
        tol=tol,
    )


@dataclass
class RollingResult:
    states: list[RegimeState]
    assignment_costs: list[tuple[float, float]]  # (c_same, c_plus) at each refit
    emerged_at: list[pd.Timestamp]  # dates when a new regime emerged


def run_rolling(
    X: pd.DataFrame,
    initial_state: RegimeState,
    refit_dates: list[pd.Timestamp],
    c_bar: float,
    alpha_assignment: float = 0.5,
    consider_emerging: bool = True,
    max_K: int = 10,
    new_regime_method: str = "worst_recent",
) -> RollingResult:
    """Run rolling retraining loop.

    Parameters
    ----------
    X : pd.DataFrame
        Full PCA-transformed signal panel, indexed by date.
    initial_state : RegimeState
        Result of the initial fit (Stage 3 in roadmap).
    refit_dates : list of timestamps
        Refit cutoffs (data through this date is used for each refit).
    c_bar : float
        Threshold for declaring a new regime. Tune empirically.
    consider_emerging : bool
        If False, always keep current K (disables the threshold policy).
        Useful for diagnostics.
    """
    states = [initial_state]
    assignment_costs = []
    emerged_at = []
    current = initial_state

    for tau in refit_dates:
        X_window = X.loc[:tau].values
        K_prev = current.K

        # Fit K-regime model (always)
        fit_same = fit_with_temporal_init(
            X_window, K_target=K_prev, previous_state=current,
            new_regime_method=new_regime_method,
        )
        assign_same = assign_labels(
            current.aligned_means, current.aligned_covars,
            fit_same.means, fit_same.covars, alpha=alpha_assignment,
        )

        # Optionally fit K+1 model
        c_plus = None
        if consider_emerging and K_prev < max_K:
            fit_plus = fit_with_temporal_init(
                X_window, K_target=K_prev + 1, previous_state=current,
                new_regime_method=new_regime_method,
            )
            assign_plus = assign_labels(
                current.aligned_means, current.aligned_covars,
                fit_plus.means, fit_plus.covars, alpha=alpha_assignment,
            )
            c_plus = assign_plus.total_cost

        c_same = assign_same.total_cost
        assignment_costs.append((c_same, c_plus))

        # Threshold policy
        emerge = (
            c_plus is not None
            and c_same > c_plus
            and c_same > c_bar
        )

        if emerge:
            chosen_fit = fit_plus
            chosen_assign = assign_plus
            new_K = K_prev + 1
            emerged_at.append(tau)
        else:
            chosen_fit = fit_same
            chosen_assign = assign_same
            new_K = K_prev

        # Build aligned parameters in canonical label order
        # assignment maps old_idx -> new_idx; we want, for each canonical (old) label,
        # the corresponding new regime's params
        n_canonical = new_K
        aligned_means = np.zeros((n_canonical, X_window.shape[1]))
        aligned_covars = np.zeros((n_canonical, X_window.shape[1], X_window.shape[1]))
        for old_idx, new_idx in chosen_assign.assignment.items():
            aligned_means[old_idx] = chosen_fit.means[new_idx]
            aligned_covars[old_idx] = chosen_fit.covars[new_idx]
        # If a new regime emerged, place it at the next canonical index
        if emerge and chosen_assign.unassigned_new:
            new_label = K_prev  # next available label
            emerging_new_idx = chosen_assign.unassigned_new[0]
            aligned_means[new_label] = chosen_fit.means[emerging_new_idx]
            aligned_covars[new_label] = chosen_fit.covars[emerging_new_idx]

        # new_to_old: position k in fit's array -> canonical label
        new_to_old = np.full(new_K, -1, dtype=int)
        for old_idx, new_idx in chosen_assign.assignment.items():
            new_to_old[new_idx] = old_idx
        if emerge and chosen_assign.unassigned_new:
            new_to_old[chosen_assign.unassigned_new[0]] = K_prev

        state = RegimeState(
            date=tau,
            fit=chosen_fit,
            K=new_K,
            new_to_old=new_to_old,
            aligned_means=aligned_means,
            aligned_covars=aligned_covars,
        )
        states.append(state)
        current = state

    return RollingResult(
        states=states,
        assignment_costs=assignment_costs,
        emerged_at=emerged_at,
    )
