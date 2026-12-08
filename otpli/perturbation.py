r"""
Copyright (C) EDF 2026

otpli.perturbation: weights, KL and ESS of Gaussian tilts.

Mean-shift (location) mode: :math:`U_i \to \mathcal{N}(\delta, 1)`,
:math:`w = \exp(\delta u)`,
:math:`\mathrm{KL} = \delta^2/2`.
Scale (variance-ratio) mode: :math:`U_i \to \mathcal{N}(0, \tau^2)` with
:math:`\tau^2 = r`,
:math:`\mathrm{KL} = \log(\tau) + 1/(2\tau^2) - 1/2`.
"""
import numpy as np
from numpy.typing import ArrayLike


def _logweights_mean(u_col: np.ndarray, delta: float) -> np.ndarray:
    r"""
    Log-weights of the mean shift (location) tilt.

    :math:`w \sim \exp(\delta u)`.
    The multiplicative constant (:math:`-\delta^2/2`) is omitted (as in
    scale mode): only differences matter after `log-sum-exp`
    normalization.

    Parameters
    ----------
    u_col : numpy.ndarray, size `(n,)`
        Standard coordinate of the perturbed variable.
    delta : float
        Signed shift in standard space.

    Returns
    -------
    numpy.ndarray
        Unnormalized log-weights.
    """
    return u_col * delta


def _logweights_var(u_col: np.ndarray, ratio: float) -> np.ndarray:
    r"""
    Log-weights of the Gaussian scale tilt.

    :math:`w \sim \exp(a u^2)` with :math:`a = (1 - 1/\tau^2)/2`,
    :math:`\tau = \sqrt{r}`.
    The multiplicative constant is omitted (as in mean mode):
    only differences matter after `log-sum-exp` normalization.

    Parameters
    ----------
    u_col : numpy.ndarray, size `(n,)`
    ratio : float
        :math:`r = V/\sigma_0^2 > 0` strict, :math:`r = 1` is nominal.

    Returns
    -------
    numpy.ndarray
        Unnormalized log-weights.
    """
    # `ratio` is a numpy float from the validated grid (finite, > 0).
    a = 0.5 * (1.0 - 1.0 / ratio)
    return a * u_col * u_col


def _kl_mean(delta: float) -> float:
    r"""
    :math:`\mathrm{KL}(P_0 \parallel P_\delta)` divergence of the mean tilt.

    :math:`P_0 = \mathcal{N}(0, 1)`,
    :math:`P_\delta = \mathcal{N}(\delta, 1)`: symmetric,
    :math:`\delta^2/2` in both directions.

    Parameters
    ----------
    delta : float

    Returns
    -------
    float
        :math:`\delta^2/2`.
    """
    return float(0.5 * delta**2)


def _kl_var(ratio: float) -> float:
    r"""
    :math:`\mathrm{KL}(P_0 \parallel P_\delta)` divergence of the scale tilt.

    :math:`P_0 = \mathcal{N}(0, 1)`, :math:`P_\delta = \mathcal{N}(0, r)`:
    :math:`\log(\sqrt{r}) + 1/(2r) - 1/2`.
    Asymmetric: the reverse :math:`\mathrm{KL}(P_\delta \parallel P_0)` is
    :math:`-\log(\sqrt{r}) + r/2 - 1/2`. The reported diagnostic keeps the
    reference-first convention :math:`\mathrm{KL}(P_0 \parallel P_\delta)`.

    Parameters
    ----------
    ratio : float
        :math:`r = \tau^2 > 0`.

    Returns
    -------
    float
    """
    if not np.isfinite(ratio) or ratio <= 0.0:
        raise ValueError(f"Variance ratio r must be > 0 strict: got {ratio!r}.")
    tau = np.sqrt(ratio)
    return float(np.log(tau) + 1.0 / (2.0 * ratio) - 0.5)


def _normalized_weights(logw: ArrayLike) -> np.ndarray:
    """
    Normalize log-weights with the log-sum-exp trick (stable, vectorizable).

    The maximum is subtracted before exponentiation, which is the
    log-sum-exp stabilization done by hand (no `scipy` call).
    Raises when no mathematically valid normalized distribution exists
    (all weights zero / non-finite); use `ess_ratio_from_logweights` for a soft
    degeneracy diagnostic (returns `0.0` instead of raising).

    Parameters
    ----------
    logw : numpy.ndarray, size `(n,)`

    Returns
    -------
    numpy.ndarray
        Weights summing to 1.
    """
    logw = np.asarray(logw, dtype=float)
    if logw.size == 0:
        raise ValueError("Weight normalization failed: empty log-weights.")
    m = np.max(logw)
    w = np.exp(logw - m)
    s = np.sum(w)
    if s <= 0.0 or not np.isfinite(s):
        raise ValueError(
            "Weight normalization failed: degenerate weights "
            f"(size={logw.size}, max_logw={float(m)!r}, sum={float(s)!r})."
        )
    return w / s
