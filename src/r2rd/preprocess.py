"""Preprocessing: standardization and PCA dimension reduction."""

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class PCAResult:
    """Container for PCA fit results."""
    components: pd.DataFrame  # (T, n_components) DataFrame, indexed by date
    explained_variance_ratio: np.ndarray
    scaler: StandardScaler
    pca: PCA

    @property
    def cumulative_variance(self) -> np.ndarray:
        return np.cumsum(self.explained_variance_ratio)


def fit_pca(
    data: pd.DataFrame,
    n_components: int | None = None,
    variance_threshold: float = 0.85,
) -> PCAResult:
    """Standardize and fit PCA.

    Parameters
    ----------
    data : pd.DataFrame
        (T, D) transformed indicator panel.
    n_components : int, optional
        If specified, use exactly this many components.
    variance_threshold : float
        If n_components is None, keep enough components to explain this fraction.
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(data.values)

    if n_components is None:
        pca = PCA().fit(X)
        cumvar = np.cumsum(pca.explained_variance_ratio_)
        n_components = int(np.searchsorted(cumvar, variance_threshold) + 1)

    pca = PCA(n_components=n_components).fit(X)
    components = pca.transform(X)

    components_df = pd.DataFrame(
        components,
        index=data.index,
        columns=[f"PC{i+1}" for i in range(n_components)],
    )

    return PCAResult(
        components=components_df,
        explained_variance_ratio=pca.explained_variance_ratio_,
        scaler=scaler,
        pca=pca,
    )


def align_pca_signs(current: PCAResult, previous: PCAResult) -> PCAResult:
    """Flip signs of PCs to maintain consistency across rolling refits.

    PCA components are sign-arbitrary. If a refit produces a PC whose loadings
    correlate negatively with the previous fit's PC, flip its sign so the
    PC time series stays continuous.
    """
    flips = np.ones(current.pca.n_components_)
    for i in range(current.pca.n_components_):
        if i >= previous.pca.n_components_:
            break
        corr = np.dot(current.pca.components_[i], previous.pca.components_[i])
        if corr < 0:
            flips[i] = -1

    if np.all(flips == 1):
        return current

    aligned_components = current.pca.components_ * flips[:, None]
    aligned_scores = current.components.values * flips[None, :]

    new_pca = PCA(n_components=current.pca.n_components_)
    new_pca.components_ = aligned_components
    new_pca.explained_variance_ = current.pca.explained_variance_
    new_pca.explained_variance_ratio_ = current.pca.explained_variance_ratio_
    new_pca.mean_ = current.pca.mean_
    new_pca.n_components_ = current.pca.n_components_
    new_pca.n_features_in_ = current.pca.n_features_in_

    aligned_df = pd.DataFrame(
        aligned_scores,
        index=current.components.index,
        columns=current.components.columns,
    )

    return PCAResult(
        components=aligned_df,
        explained_variance_ratio=current.explained_variance_ratio,
        scaler=current.scaler,
        pca=new_pca,
    )
