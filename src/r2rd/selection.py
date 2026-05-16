"""Model selection: BIC for family choice, Silhouette for K within a family."""

from dataclasses import dataclass
import numpy as np
from sklearn.metrics import silhouette_score
from .hmm_fit import fit_hmm, HMMFit


@dataclass
class SelectionResult:
    K: int
    fit: HMMFit
    bic_scores: dict[int, float]
    silhouette_scores: dict[int, float]


def select_K(
    X: np.ndarray,
    K_candidates: list[int],
    n_init: int = 10,
    use_silhouette: bool = True,
    **fit_kwargs,
) -> SelectionResult:
    """Fit Gaussian HMM for each K in K_candidates, return best by Silhouette.

    BIC is computed for each candidate too (informational); the actual selection
    within the Gaussian HMM family is by Silhouette per the R2-RD paper.

    For cross-family selection (Gaussian HMM vs GMM-HMM etc.), call this once per
    family and compare BIC of the family-winners.
    """
    bic_scores = {}
    sil_scores = {}
    fits = {}

    n_obs = X.shape[0]
    for K in K_candidates:
        fit = fit_hmm(X, K=K, n_init=n_init, **fit_kwargs)
        labels = fit.decode(X)
        bic_scores[K] = fit.bic(n_obs)
        # Silhouette needs at least 2 distinct labels and < n_obs labels
        n_unique = len(np.unique(labels))
        if 1 < n_unique < n_obs:
            sil_scores[K] = silhouette_score(X, labels)
        else:
            sil_scores[K] = -np.inf
        fits[K] = fit

    if use_silhouette:
        best_K = max(sil_scores, key=sil_scores.get)
    else:
        best_K = min(bic_scores, key=bic_scores.get)

    return SelectionResult(
        K=best_K,
        fit=fits[best_K],
        bic_scores=bic_scores,
        silhouette_scores=sil_scores,
    )
