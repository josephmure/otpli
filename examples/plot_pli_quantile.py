"""Toy Gaussian PLI curves (Y = X0 + X1), with native plot."""

import numpy as np
import openturns as ot

import otpli

ot.RandomGenerator.SetSeed(0)
dist = ot.JointDistribution([ot.Normal(0.0, 1.0)] * 2)
dist.setDescription(["Input1", "Input2"])
X = dist.getSample(3000)
Y = X.getMarginal(["Input1"]) + X.getMarginal(["Input2"])

# --- MEAN ---
mean_shifts = np.linspace(-2, 2, 9)
pli_mean = otpli.PerturbedLawIndices(dist, otpli.Quantile(0.95), n_bootstrap=200)
res_mean = pli_mean.compute_mean(X, Y, shifts=mean_shifts)
print("--- MEAN ---")
print("grid      :", res_mean.grid)
print("KL        :", res_mean.kl)
print("PLI       :")
print(res_mean.pli)
print("ESS/N     :")
print(res_mean.ess_ratio)

fig_mean, _, _ = res_mean.plot()
fig_mean.savefig("pli_mean.png", dpi=150)
print("saved pli_mean.png")

# --- VAR ---
var_ratios = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 4.0])
pli_var = otpli.PerturbedLawIndices(dist, otpli.Quantile(0.95), n_bootstrap=200)
res_var = pli_var.compute_var(X, Y, ratios=var_ratios)
print("--- VAR ---")
print("grid      :", res_var.grid)
print("KL        :", res_var.kl)
print("PLI       :")
print(res_var.pli)
print("ESS/N     :")
print(res_var.ess_ratio)

fig_var, _, _ = res_var.plot()
fig_var.savefig("pli_var.png", dpi=150)
print("saved pli_var.png")
