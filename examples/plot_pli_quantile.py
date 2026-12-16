"""Toy Gaussian PLI curves (Y = X0 + X1), with native plot."""

import numpy as np
import openturns as ot

import otpli

ot.RandomGenerator.SetSeed(0)
dist = ot.JointDistribution([ot.Normal(0.0, 1.0)] * 2)
dist.setDescription(["Input1", "Input2"])
X = dist.getSample(3000)
Y = ot.Sample((np.asarray(X).sum(axis=1)).reshape(-1, 1).tolist())

for mode, grid, fn in [
    ("MEAN", np.linspace(-2, 2, 9), "compute_mean"),
    ("VAR", np.array([0.25, 0.5, 1.0, 2.0, 3.0, 4.0]), "compute_var"),
]:
    pli = otpli.PerturbedLawIndices(dist, otpli.Quantile(0.95), n_bootstrap=200)
    kw = {"shifts": grid} if mode == "MEAN" else {"ratios": grid}
    res = getattr(pli, fn)(X, Y, **kw)
    print(f"--- {mode} ---")
    print("grid      :", res.grid)
    print("KL        :", np.round(res.kl, 4))
    print("PLI X0    :", np.round(res.pli[:, 0], 3))
    print("ESS/N X0  :", np.round(res.ess_ratio[:, 0], 3))
    if res.pli_low is not None:
        print("PLI_low X0:", np.round(res.pli_low[:, 0], 3))

    fig, _, _ = res.plot()
    out = f"pli_{mode.lower()}.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
