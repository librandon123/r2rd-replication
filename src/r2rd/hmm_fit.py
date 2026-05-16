"""HMM fitting with support for temporal initialization."""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from hmmlearn.hmm import GaussianHMM


@dataclass
class HMMFit:
    """Container for an HMM fit. All you need for downstream steps."""
    model: GaussianHMM
    log_likelihood: float
    n_iter: int
    K: int
    D: int

    @property
    def means(self) -> np.ndarray:
        return self.model.means_

    @property
    def covars(self) -> np.ndarray:
        return self.model.covars_

    @property
    def transmat(self) -> np.ndarray:
        return self.model.transmat_

    @property
    def startprob(self) -> np.ndarray:
        return self.model.startprob_

    def decode(self, X: np.ndarray) -> np.ndarray:
        """Viterbi decode."""
        return self.model.predict(X)

    def posterior_decode(self, X: np.ndarray) -> np.ndarray:
        """Argmax of smoothed posteriors (alternative to Viterbi)."""
        gamma = self.model.predict_proba(X)
        return np.argmax(gamma, axis=1)

    def n_params(self) -> int:
        """Free parameter count for BIC."""
        K, D = self.K, self.D
        # startprob: K-1, transmat: K*(K-1), means: K*D, covars (full): K*D*(D+1)/2
        return (K - 1) + K * (K - 1) + K * D + K * D * (D + 1) // 2

    def bic(self, n_obs: int) -> float:
        return -2 * self.log_likelihood + self.n_params() * np.log(n_obs)


def fit_hmm(
    X: np.ndarray,
    K: int,
    init_means: Optional[np.ndarray] = None,
    init_covars: Optional[np.ndarray] = None,
    init_transmat: Optional[np.ndarray] = None,
    init_startprob: Optional[np.ndarray] = None,
    n_init: int = 1,
    n_iter: int = 200,
    tol: float = 1e-4,
    covariance_type: str = "full",
    covars_prior: float = 1e-3,
    random_state: int = 42,
) -> HMMFit:
    """Fit a Gaussian HMM, optionally with explicit initial parameters.

    If init_* arrays are passed, init_params is disabled and EM starts from them.
    If they're not passed, hmmlearn handles initialization and we optionally
    multi-start (n_init > 1) keeping the best by log-likelihood.

    Note: when init_means is provided, we set init_params to "" so hmmlearn
    doesn't overwrite our initialization. params="stmc" tells EM to update
    startprob, transmat, means, covars.
    """
    n_obs, D = X.shape
    use_custom_init = init_means is not None

    if use_custom_init:
        model = GaussianHMM(
            n_components=K,
            covariance_type=covariance_type,
            n_iter=n_iter,
            tol=tol,
            covars_prior=covars_prior,
            init_params="",
            params="stmc",
            random_state=random_state,
        )
        model.startprob_ = init_startprob if init_startprob is not None else np.ones(K) / K
        model.transmat_ = init_transmat if init_transmat is not None else np.full((K, K), 1 / K)
        model.means_ = init_means
        # hmmlearn expects covars in a specific shape depending on covariance_type
        if init_covars is not None:
            model.covars_ = init_covars
        else:
            model.covars_ = np.tile(np.eye(D), (K, 1, 1))
        model.fit(X)
        ll = model.score(X)
        return HMMFit(model=model, log_likelihood=ll, n_iter=model.monitor_.iter, K=K, D=D)
    else:
        best = None
        for seed in range(random_state, random_state + n_init):
            model = GaussianHMM(
                n_components=K,
                covariance_type=covariance_type,
                n_iter=n_iter,
                tol=tol,
                covars_prior=covars_prior,
                random_state=seed,
            )
            try:
                model.fit(X)
                ll = model.score(X)
            except Exception as e:
                print(f"Fit failed for seed {seed}: {e}")
                continue
            if best is None or ll > best.log_likelihood:
                best = HMMFit(
                    model=model,
                    log_likelihood=ll,
                    n_iter=model.monitor_.iter,
                    K=K,
                    D=D,
                )
        if best is None:
            raise RuntimeError("All HMM fits failed")
        return best
