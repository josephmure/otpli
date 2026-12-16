r"""
Copyright (C) EDF 2026

otpli.indices: PerturbedLawIndices and associated PerturbedLawIndicesResult classes.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
import openturns as ot
from numpy.typing import ArrayLike

from .perturbation import (
    _kl_mean,
    _kl_var,
    _logweights_mean,
    _logweights_var,
    _normalized_weights,
)
from .quantity import DomainProbability
from .utils import (
    check_independent,
    check_standard_normal,
    ess_ratio_from_logweights,
    physical_to_standard,
    to_sample,
    warn_if_low_ess,
)


def _point_with_description(values: ArrayLike, descriptions: list[str]):
    """Build an `ot.PointWithDescription` carrying component descriptions."""
    vals = [float(v) for v in np.ravel(np.asarray(values, dtype=float))]
    names = [str(n) for n in descriptions]
    if len(vals) != len(names):
        raise ValueError(
            "Values and descriptions must have the same size: "
            f"got {len(vals)} values and {len(names)} names."
        )
    return ot.PointWithDescription(list(zip(names, vals, strict=True)))


@dataclass
class PerturbedLawIndicesResult:
    """PLI result: four blocks + diagnostics, as OpenTURNS objects."""

    mode: Literal["mean", "var"]
    grid: ot.Point  # (K,): delta shifts or r ratios
    pli: ot.Sample  # (K, d), columns described by input names
    pli_low: (
        ot.Sample | None
    )  # (K, d); bootstrap, or analytic Central Limit Theorem (CLT) intervals for DomainProbability
    pli_high: ot.Sample | None
    quantity: ot.Sample  # (K, d): perturbed Q
    quantity_low: ot.Sample | None
    quantity_high: ot.Sample | None
    quantity_nominal: ot.PointWithDescription  # (d,) nominal Q per input
    ess_ratio: ot.Sample  # (K, d)
    kl: ot.Point  # (K,): KL(P0 || Pdelta) diagnostic

    def plot(
        self,
        inputs: int | str | list[int | str] | None = None,
        ax: object = None,
    ) -> tuple:
        """Plot PLI curves with confidence bands and ESS/N on a twin axis.

        Parameters
        ----------
        inputs : int, str or list of int/str, optional
            Inputs to plot, as indices or variable names (resolved
            against the column descriptions, i.e. the input names).
            Default: all `d` inputs.
        ax : matplotlib axis, optional
            Existing axis for the PLI curves (a twin ESS/N axis is
            created automatically). A new figure is created when omitted.

        Returns
        -------
        (fig, ax_pli, ax_ess)
            Figure, PLI axis and ESS/N axis. Call `fig.savefig(...)`
            to export.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "Plotting requires matplotlib: install it "
                "(e.g. `pip install matplotlib`)."
            ) from None
        d = self.pli.getDimension()
        names = [str(n) for n in self.pli.getDescription()]
        if inputs is None:
            sel = list(range(d))
        else:
            requested = (
                [inputs] if isinstance(inputs, (int, str, np.integer)) else list(inputs)
            )
            sel = []
            for item in requested:
                if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                    i = int(item)
                elif isinstance(item, str):
                    if item not in names:
                        raise ValueError(
                            f"Unknown input name: got {item!r} (available: {names!r})."
                        )
                    i = names.index(item)
                else:
                    raise TypeError(
                        f"Inputs must be indices or variable names: got {item!r}."
                    )
                if i < 0 or i >= d:
                    raise ValueError(
                        f"Input indices must be in [0, {d}): got {requested!r}."
                    )
                sel.append(i)
        xlabel = "shift δ" if self.mode == "mean" else "ratio r"
        if ax is None:
            _fig, ax = plt.subplots()
        else:
            _fig = ax.figure
        has_ci = self.pli_low is not None and self.pli_high is not None

        def _name(i: int) -> str:
            desc = self.pli.getDescription()
            if i < len(desc) and str(desc[i]):
                return str(desc[i])
            return f"X{i}"

        for i in sel:
            name = _name(i)
            # Single-column slices are flattened to 1D Points
            (line,) = ax.plot(
                self.grid, self.pli[:, i].asPoint(), "o-", label=f"PLI {name}"
            )
            if has_ci:
                ax.fill_between(
                    self.grid,
                    self.pli_low[:, i].asPoint(),
                    self.pli_high[:, i].asPoint(),
                    color=line.get_color(),
                    alpha=0.2,
                )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("PLI")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=len(sel))
        ax2 = ax.twinx()
        for i in sel:
            ax2.plot(
                self.grid,
                self.ess_ratio[:, i].asPoint(),
                "s--",
                label=f"ESS/N {_name(i)}",
            )
        ax2.set_ylabel("ESS/N")
        _fig.suptitle(f"PLI {self.mode}")
        _fig.tight_layout()
        return _fig, ax, ax2


class PerturbedLawIndices:
    r"""
    Gaussian PLI engine on an existing sample (no model re-evaluation).

    Parameters
    ----------
    distribution : :class:`openturns.Distribution`
        Joint input distribution (v1: independent, Gaussian standard).
    quantity : callable
        Quantity :math:`Q(y, w)` with `y, w` 1D arrays size `(N,)` and
        float return. Any callable with this signature is accepted.
    n_bootstrap : int
        Number of replicates (default 0: no bootstrap confidence
        interval; set > 0 to enable). Must be 0 with a `DomainProbability`
        quantity: bootstrap is disabled for this QoI, whose intervals always
        come from the closed-form Central Limit Theorem (CLT).
    confidence : float
        Confidence level in `(0, 1)` (default 0.95). Ignored if
        `n_bootstrap=0`, except for the analytic `DomainProbability`
        intervals which always use it.
    absolute_variation : bool
        `False` (default): relative variation :math:`Q_d/Q_0 - 1`, dimensionless
        and comparable across quantities of different natures (recommended).
        `True`: absolute fallback :math:`Q_d - Q_0`, for null references.
    ess_threshold : float
        Indicative :math:`\mathrm{ESS}/N` warning threshold (default 0.01).
    n_jobs : int
        Bootstrap workers via stdlib threads (default -1: all available cores;
        1: sequential; >1: `ThreadPoolExecutor`, same results whatever
        `n_jobs`). Replicate seeds are drawn from the global OpenTURNS
        `RandomGenerator`: call `ot.RandomGenerator.SetSeed()` beforehand
        for reproducibility.
    """

    def __init__(
        self,
        distribution: ot.Distribution,
        quantity: Callable[[np.ndarray, np.ndarray], float],
        n_bootstrap: int = 0,
        confidence: float = 0.95,
        absolute_variation: bool = False,
        ess_threshold: float = 0.01,
        n_jobs: int = -1,
    ) -> None:
        if not 0.0 < float(confidence) < 1.0:
            raise ValueError(f"confidence must be in (0, 1): got {confidence!r}.")
        if int(n_bootstrap) < 0:
            raise ValueError(f"n_bootstrap must be >= 0: got {n_bootstrap!r}.")
        try:
            thr = float(ess_threshold)
        except (TypeError, ValueError):
            raise ValueError(
                f"ess_threshold must be in [0, 1]: got {ess_threshold!r}."
            ) from None
        if not 0.0 <= thr <= 1.0:
            raise ValueError(f"ess_threshold must be in [0, 1]: got {ess_threshold!r}.")
        if isinstance(quantity, DomainProbability) and int(n_bootstrap) != 0:
            raise ValueError(
                "Bootstrap is disabled for DomainProbability quantities: "
                "confidence intervals come from the closed-form CLT, "
                f"set n_bootstrap=0 (got n_bootstrap={n_bootstrap!r})."
            )
        try:
            nj = int(n_jobs)
            if float(n_jobs) != nj:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError(
                f"n_jobs must be an integer >= 1 or -1: got {n_jobs!r}."
            ) from None
        if nj == -1:
            import os

            nj = os.cpu_count() or 1
        if nj < 1:
            raise ValueError(f"n_jobs must be an integer >= 1 or -1: got {n_jobs!r}.")
        # Fail-fast: reject unsupported distributions at construction (P7).
        check_independent(distribution)
        check_standard_normal(distribution)
        self.distribution = distribution
        self.quantity = quantity
        self.n_bootstrap = int(n_bootstrap)
        self.confidence = float(confidence)
        self.absolute_variation = bool(absolute_variation)
        self.ess_threshold = thr
        self.n_jobs = nj

    # -- internals ----------------------------------------------------
    def _prepare(self, X: ot.Sample, Y: ot.Sample) -> tuple[np.ndarray, np.ndarray]:
        """Validate `(X, Y)` and map `X` to standard space.

        Parameters
        ----------
        X : array-like, size `(N, d)`
            Physical inputs; `d` must match the distribution dimension.
        Y : array-like, size `(N, 1)`
            Scalar model outputs, must be finite (2D like `X`,
            homogeneous to an OpenTURNS `Sample`).

        Returns
        -------
        U : numpy.ndarray, size `(N, d)`
            Standard-space coordinates :math:`U = T(X)`.
        y : numpy.ndarray, size `(N,)`
            Flattened outputs.
        """
        try:
            Xn = np.asarray(X, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(
                f"X must be convertible to a 2D float array: got {type(X).__name__}."
            ) from None
        try:
            Yn = np.asarray(Y, dtype=float)
        except (TypeError, ValueError):
            raise ValueError(
                f"Y must be convertible to a float array: got {type(Y).__name__}."
            ) from None
        if Xn.ndim != 2:
            raise ValueError(f"X must be 2D (N, d): got shape={Xn.shape}.")
        if Xn.shape[0] == 0:
            raise ValueError("X must be non-empty: got N=0.")
        if Xn.shape[1] != self.distribution.getDimension():
            raise ValueError(
                "X dimension must match distribution dimension: "
                f"got dim(X)={Xn.shape[1]}, "
                f"dim(distribution)={self.distribution.getDimension()}."
            )
        if Yn.ndim != 2:
            raise ValueError(f"Y must be 2D (N, 1): got shape={Yn.shape}.")
        if Yn.shape[1] != 1:
            raise ValueError(f"Y must have dimension 1: got shape={Yn.shape}.")
        if Xn.shape[0] != Yn.shape[0]:
            raise ValueError(
                "X and Y must have the same size: "
                f"got size(X)={Xn.shape[0]}, size(Y)={Yn.shape[0]}."
            )
        # T accepts Sample / ndarray / list: pass the validated array directly.
        U = physical_to_standard(self.distribution, Xn)
        y = Yn[:, 0]
        return U, y

    @staticmethod
    def _as_grid(values: ArrayLike, name: str, *, positive: bool = False) -> np.ndarray:
        """Validate a perturbation grid as a finite 1D float array.

        Grids must be strictly increasing, so that result rows follow
        the perturbation in order and plotting is unambiguous.

        Parameters
        ----------
        values : array-like
            Candidate grid values, strictly increasing.
        name : str
            Parameter name used in error messages.
        positive : bool
            If True, require strictly positive values (var ratios).

        Returns
        -------
        numpy.ndarray
            Flattened finite grid.
        """
        try:
            g = np.asarray(values, dtype=float).ravel()
        except (TypeError, ValueError):
            raise ValueError(
                f"{name} must be a 1D finite float array: got {values!r}."
            ) from None
        if g.size == 0:
            raise ValueError(f"{name} must be non-empty.")
        if not np.all(np.isfinite(g)):
            n_bad = int(np.sum(~np.isfinite(g)))
            raise ValueError(
                f"{name} must be finite: got n_nonfinite={n_bad} in {g[:8]!r}."
            )
        if positive and np.any(g <= 0.0):
            raise ValueError(
                f"{name} must be > 0: got min={float(np.min(g))!r} in {g[:8]!r}."
            )
        if g.size > 1 and not bool(np.all(np.diff(g) > 0.0)):
            (k,) = np.nonzero(np.diff(g) <= 0.0)
            raise ValueError(
                f"{name} must be strictly increasing: "
                f"got {name}[{int(k[0])}]={float(g[int(k[0])])!r} >= "
                f"{name}[{int(k[0]) + 1}]={float(g[int(k[0]) + 1])!r}."
            )
        return g

    def _pli_from_quantities(self, qd: float, q0: float) -> float:
        """Compute one PLI value from perturbed and nominal quantities.

        Parameters
        ----------
        qd : float
            Perturbed quantity :math:`Q_d`.
        q0 : float
            Nominal quantity :math:`Q_0`.

        Returns
        -------
        float
            :math:`Q_d/Q_0 - 1` in relative mode, :math:`Q_d - Q_0` in absolute mode.
            In relative mode a null :math:`Q_0` naturally raises
            `ZeroDivisionError`; use `absolute_variation=True` for null
            references. Infinite references follow extended-real arithmetic:
            `+inf/+inf` (relative) and `+inf - +inf` (absolute) are
            indeterminate and yield `nan`; other infinite cases propagate
            (`inf/finite` → `±inf`, `finite/inf` → `-1.0` in relative mode).
        """
        if not self.absolute_variation:
            return float(qd) / float(q0) - 1.0
        return float(qd) - float(q0)

    def _bootstrap_intervals(
        self,
        U: np.ndarray,
        y: np.ndarray,
        grid: np.ndarray,
        logw_fn: Callable[[np.ndarray, float], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Joint `(U, Y)` bootstrap confidence intervals.

        One child seed per replicate is drawn from the global OpenTURNS
        `RandomGenerator` (no `(B, N)` index array); results are identical
        whatever `n_jobs` is, and reproducible after
        `ot.RandomGenerator.SetSeed()`.

        Parameters
        ----------
        U : numpy.ndarray, size `(N, d)`
            Standard-space inputs.
        y : numpy.ndarray, size `(N,)`
            Model outputs.
        grid : numpy.ndarray, size `(K,)`
            Perturbation grid (shifts or ratios).
        logw_fn : callable
            `logw_fn(u_col, g)` returning unnormalized log-weights.

        Returns
        -------
        pli_low, pli_high : numpy.ndarray, size `(K, d)`
            PLI confidence bounds.
        q_low, q_high : numpy.ndarray, size `(K, d)`
            Perturbed-quantity confidence bounds.
        """
        N = len(y)
        d = U.shape[1]
        K = len(grid)
        boot_qd = np.zeros((self.n_bootstrap, K, d))
        boot_t = np.zeros((self.n_bootstrap, K, d))
        alpha_low = (1.0 - self.confidence) / 2.0
        alpha_high = (1.0 + self.confidence) / 2.0
        # Child seeds come from the global OpenTURNS generator: reproducibility
        # is driven by ot.RandomGenerator.SetSeed(), no user seed needed.
        child_seeds = [
            int(ot.RandomGenerator.IntegerGenerate(2**31 - 1))
            for _ in range(self.n_bootstrap)
        ]
        w0b = _normalized_weights(np.zeros(N))

        def _one(b: int) -> tuple[np.ndarray, np.ndarray]:
            """Compute one joint bootstrap replicate.

            Parameters
            ----------
            b : int
                Replicate index (selects the child seed).

            Returns
            -------
            qd_row : numpy.ndarray, size `(K, d)`
                Perturbed quantities for this replicate.
            t_row : numpy.ndarray, size `(K, d)`
                PLI values for this replicate.
            """
            rb = np.random.default_rng(child_seeds[b])
            idx_b = rb.integers(0, N, size=N)
            yb, Ub = y[idx_b], U[idx_b]
            q0b = self.quantity(yb, w0b)
            qd_row = np.empty((K, d))
            t_row = np.empty((K, d))
            for j, g in enumerate(grid):
                for i in range(d):
                    wb = _normalized_weights(logw_fn(Ub[:, i], g))
                    qdb = self.quantity(yb, wb)
                    qd_row[j, i] = qdb
                    t_row[j, i] = self._pli_from_quantities(qdb, q0b)
            return qd_row, t_row

        if self.n_jobs == 1:
            for b in range(self.n_bootstrap):
                boot_qd[b], boot_t[b] = _one(b)
        else:
            with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
                for b, (qd_b, t_b) in enumerate(ex.map(_one, range(self.n_bootstrap))):
                    boot_qd[b], boot_t[b] = qd_b, t_b
        return (
            np.quantile(boot_t, alpha_low, axis=0),
            np.quantile(boot_t, alpha_high, axis=0),
            np.quantile(boot_qd, alpha_low, axis=0),
            np.quantile(boot_qd, alpha_high, axis=0),
        )

    def _analytic_intervals_domain(
        self,
        U: np.ndarray,
        y: np.ndarray,
        grid: np.ndarray,
        logw_fn: Callable[[np.ndarray, float], np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r"""Central Limit Theorem (CLT)-based confidence intervals for `DomainProbability` (no bootstrap).

        Closed form from Lemaitre et al. (2015): the perturbed failure
        probability estimator and the nominal one are jointly asymptotically
        normal with covariance :math:`\Sigma`, propagated to the PLI by the
        delta method. With :math:`I_i = \mathbb{1}_D(y_i)`,
        :math:`r_i` the density ratios rescaled to :math:`\mathbb{E}[r] = 1`,
        :math:`P_0 = \bar I` and :math:`P_\delta = \overline{rI}`:

        :math:`\Sigma = \begin{pmatrix} P_0(1-P_0) &
        P_\delta(1-P_0) \\ P_\delta(1-P_0) & s^2 \end{pmatrix}`,
        :math:`s^2 = \overline{(rI)^2} - P_\delta^2`,
        :math:`\nabla S = (-P_\delta/P_0^2,\ 1/P_0)` in relative mode,
        :math:`(-1,\ 1)` in absolute mode,
        :math:`\hat\sigma_S = \sqrt{\nabla S^\top \Sigma \nabla S / N}`.

        Bounds are :math:`\pm z_{(1+c)/2}\,\hat\sigma` with `z` the standard
        normal quantile at `self.confidence`, centered on the point
        estimates. Cost is :math:`O(K \cdot d \cdot N)` with no resampling.

        Parameters
        ----------
        U : numpy.ndarray, size `(N, d)`
            Standard-space inputs.
        y : numpy.ndarray, size `(N,)`
            Model outputs.
        grid : numpy.ndarray, size `(K,)`
            Perturbation grid (shifts or ratios).
        logw_fn : callable
            `logw_fn(u_col, g)` returning unnormalized log-weights
            (multiplicative constants cancel out).

        Returns
        -------
        pli_low, pli_high : numpy.ndarray, size `(K, d)`
            PLI confidence bounds.
        q_low, q_high : numpy.ndarray, size `(K, d)`
            Perturbed-probability confidence bounds.
        """
        if not isinstance(self.quantity, DomainProbability):
            raise TypeError(
                "Analytic CLT intervals require a DomainProbability quantity: "
                f"got {type(self.quantity).__name__}."
            )
        N = len(y)
        d = U.shape[1]
        K = len(grid)
        z = ot.DistFunc.qNormal((1.0 + self.confidence) / 2.0)
        mask = self.quantity.event_mask(y)
        indic = mask.astype(float)
        P0 = float(np.mean(indic))
        pli_low = np.zeros((K, d))
        pli_high = np.zeros((K, d))
        q_low = np.zeros((K, d))
        q_high = np.zeros((K, d))
        for j, g in enumerate(grid):
            for i in range(d):
                w = _normalized_weights(logw_fn(U[:, i], g))
                r = N * np.asarray(w, dtype=float)
                r_indic = r * indic
                Pd = float(np.mean(r_indic))
                s2 = max(float(np.mean(r_indic * r_indic) - Pd * Pd), 0.0)
                half_q = z * float(np.sqrt(s2 / N))
                qd = float(np.sum(w[mask]))
                q_low[j, i] = qd - half_q
                q_high[j, i] = qd + half_q
                if self.absolute_variation:
                    grad = np.array([-1.0, 1.0])
                else:
                    grad = np.array([-Pd / P0**2, 1.0 / P0])
                cov = np.array(
                    [
                        [P0 * (1.0 - P0), Pd * (1.0 - P0)],
                        [Pd * (1.0 - P0), s2],
                    ]
                )
                half_pli = z * float(np.sqrt(max(grad @ cov @ grad, 0.0) / N))
                qd_pli = self._pli_from_quantities(qd, P0)
                pli_low[j, i] = qd_pli - half_pli
                pli_high[j, i] = qd_pli + half_pli
        return pli_low, pli_high, q_low, q_high

    def _run_grid(
        self,
        U: np.ndarray,
        y: np.ndarray,
        grid: np.ndarray,
        logw_fn: Callable[[np.ndarray, float], np.ndarray],
        kl_fn: Callable[[float], float],
        mode: Literal["mean", "var"],
    ) -> PerturbedLawIndicesResult:
        r"""Run the full PLI grid in standard space, with joint bootstrap.

        Parameters
        ----------
        U : numpy.ndarray, size `(N, d)`
            Standard-space inputs.
        y : numpy.ndarray, size `(N,)`
            Model outputs.
        grid : numpy.ndarray, size `(K,)`
            Perturbation grid (shifts or ratios).
        logw_fn : callable
            `logw_fn(u_col, g)` returning unnormalized log-weights.
        kl_fn : callable
            `kl_fn(g)` returning :math:`\mathrm{KL}(P_0 \parallel P_\delta)`.
        mode : {"mean", "var"}
            Tilt mode, stored in the result.

        Returns
        -------
        PerturbedLawIndicesResult
            PLI, quantities, :math:`\mathrm{ESS}/N`,
            :math:`\mathrm{KL}` and confidence intervals (bootstrap, or
            closed-form CLT for `DomainProbability` when `n_bootstrap=0`).
        """
        d = U.shape[1]
        K = len(grid)
        N = len(y)
        w0 = _normalized_weights(np.zeros(N))
        # 1D QoI: single nominal call, repeated for each input (shape (d,))
        q0 = np.full(d, self.quantity(y, w0))
        pli = np.zeros((K, d))
        quant = np.zeros((K, d))
        ess = np.zeros((K, d))
        kl = np.array([kl_fn(g) for g in grid], dtype=float)
        for j, g in enumerate(grid):
            for i in range(d):
                logw = logw_fn(U[:, i], g)
                w = _normalized_weights(logw)
                ess[j, i] = ess_ratio_from_logweights(logw)
                qd = self.quantity(y, w)
                quant[j, i] = qd
                pli[j, i] = self._pli_from_quantities(qd, q0[i])
        warn_if_low_ess(np.asarray(grid), ess, self.ess_threshold)
        if self.n_bootstrap > 0:
            pli_low, pli_high, q_low, q_high = self._bootstrap_intervals(
                U, y, grid, logw_fn
            )
        elif isinstance(self.quantity, DomainProbability):
            # Closed-form CLT intervals (Lemaitre et al. 2015) instead of
            # bootstrap: same output shapes, no resampling.
            pli_low, pli_high, q_low, q_high = self._analytic_intervals_domain(
                U, y, grid, logw_fn
            )
        else:
            pli_low = pli_high = q_low = q_high = None
        names = [str(n) for n in self.distribution.getDescription()]
        if len(names) != d:
            names = [f"X{i}" for i in range(d)]
        grid_values = np.asarray(grid, dtype=float).ravel()
        kl_values = np.asarray(kl, dtype=float).ravel()
        return PerturbedLawIndicesResult(
            mode=mode,
            grid=ot.Point(list(grid_values)),
            pli=to_sample(pli, names),
            pli_low=to_sample(pli_low, names) if pli_low is not None else None,
            pli_high=to_sample(pli_high, names) if pli_high is not None else None,
            quantity=to_sample(quant, names),
            quantity_low=to_sample(q_low, names) if q_low is not None else None,
            quantity_high=to_sample(q_high, names) if q_high is not None else None,
            quantity_nominal=_point_with_description(q0, names),
            ess_ratio=to_sample(ess, names),
            kl=ot.Point(list(kl_values)),
        )

    # -- API ----------------------------------------------------------
    def compute_mean(
        self, X: ot.Sample, Y: ot.Sample, shifts: ArrayLike
    ) -> PerturbedLawIndicesResult:
        r"""
        PLI under mean tilt: signed :math:`\delta` in standard space.

        Parameters
        ----------
        X : :class:`openturns.Sample`, size `(N, d)`
        Y : :class:`openturns.Sample`, size `(N, 1)`
        shifts : array_like, size `(K,)`
            Grid covering :math:`\delta < 0` and :math:`\delta > 0`.

        Returns
        -------
        PerturbedLawIndicesResult
        """
        shifts = self._as_grid(shifts, "shifts")
        U, y = self._prepare(X, Y)
        return self._run_grid(U, y, shifts, _logweights_mean, _kl_mean, "mean")

    def compute_var(
        self, X: ot.Sample, Y: ot.Sample, ratios: ArrayLike
    ) -> PerturbedLawIndicesResult:
        r"""
        PLI under Gaussian scale tilt: :math:`r = V/\sigma_0^2`.

        Parameters
        ----------
        X : :class:`openturns.Sample`, size `(N, d)`
        Y : :class:`openturns.Sample`, size `(N, 1)`
        ratios : array_like, size `(K,)`
            Grid with :math:`r > 0` covering :math:`r < 1` and
            :math:`r > 1`; :math:`r = 1` is nominal.

        Returns
        -------
        PerturbedLawIndicesResult
        """
        ratios = self._as_grid(ratios, "ratios", positive=True)
        U, y = self._prepare(X, Y)
        return self._run_grid(U, y, ratios, _logweights_var, _kl_var, "var")
