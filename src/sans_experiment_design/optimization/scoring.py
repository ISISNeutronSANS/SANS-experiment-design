"""Optimal experiment design scoring metrics (D-optimality, A-optimality, E-optimality)."""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def covariance_from_fisher(fisher: np.ndarray, ridge: float = 1e-12) -> np.ndarray:
    """Return a regularized covariance matrix estimate from a Fisher information matrix.

    Applies relative Tikhonov regularization scaled to the diagonal elements:
        F_reg = F + diag(max(ridge * sqrt(diag(F)), ridge))
    """
    diag = np.diag(fisher)
    scale = np.sqrt(np.maximum(diag, 1e-30))
    reg_diag = np.maximum(scale * ridge, ridge)
    regularized = fisher + np.diag(reg_diag)
    return np.linalg.pinv(regularized, hermitian=True)


def score_design(
    fisher: np.ndarray,
    target_indices: Sequence[int],
    metric: str = "determinant",
    ridge: float = 1e-12,
) -> Tuple[float, np.ndarray]:
    """Convert a Fisher information matrix into a scalar optimization score.

    Implements rigorous subset optimality criteria:
    - 'determinant' (D_s-optimality): Maximizes log det(Sigma_target^-1) = -log det(Sigma_target),
      properly evaluating the generalized variance of target parameters marginalized over nuisance parameters.
    - 'a_optimality' (A-optimality): Minimizes the trace of target parameter covariance -Tr(Sigma_target).
    - 'e_optimality' (E-optimality): Minimizes the maximum variance / largest eigenvalue of Sigma_target.
    """
    covariance = covariance_from_fisher(fisher, ridge)
    target_cov = covariance[np.ix_(target_indices, target_indices)]

    if metric == "determinant":
        sign, logdet = np.linalg.slogdet(target_cov)
        score = -float(logdet) if sign > 0 else float("-inf")
    elif metric == "a_optimality":
        score = -float(np.trace(target_cov))
    elif metric == "e_optimality":
        eigenvalues = np.linalg.eigvalsh(target_cov)
        max_eig = float(np.max(eigenvalues))
        score = -max_eig if max_eig > 0 else float("-inf")
    else:
        raise ValueError(f"Unsupported metric: {metric}. Choose determinant, a_optimality, or e_optimality.")

    return score, covariance
