"""Figure 1: accept/reject regions of the three reject-option predictors on
heteroscedastic Bayesian linear regression (all quantities in closed form).

Bands are drawn in prediction units, i.e. as square roots of the squared-loss
uncertainties.  The lower strip shows the three uncertainties and thresholds.
"""

from pathlib import Path

import numpy as np

from style import COL, setup

plt = setup()
FIG = Path(__file__).resolve().parent.parent.parent / "ijcai2027" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(3)
theta = np.array([0.5, 1.0])                 # slope, offset
m = 10
lam = 10.0                                   # prior variance of each parameter


def v(x):                                    # known noise variance
    return 0.1 + 0.04 * (x + 8.0) ** 2


def phi(x):
    return np.stack([x, np.ones_like(x)], axis=-1)


x_tr = rng.standard_normal(m)
y_tr = phi(x_tr) @ theta + rng.standard_normal(m) * np.sqrt(v(x_tr))
X = phi(x_tr)
Sinv = 1.0 / v(x_tr)
Sigma = np.linalg.inv((X.T * Sinv) @ X + np.eye(2) / lam)
mu = Sigma @ ((X.T * Sinv) @ y_tr)

xs = np.linspace(-15, 6, 600)
P = phi(xs)
mean_true = P @ theta
mean_post = P @ mu
A = v(xs)
E = np.einsum("ij,jk,ik->i", P, Sigma, P)
T = A + E
eps, delta = 3.0, 1.0                       # rejection costs (squared-loss units)

panels = [("Aleatoric (known $\\theta$)", A, eps, mean_true, "A"),
          ("Bayesian (total)", T, eps, mean_post, "T"),
          ("Epistemic (proposed)", E, delta, mean_post, "E")]

fig, axes = plt.subplots(2, 3, figsize=(7.0, 2.55), sharex=True,
                         gridspec_kw=dict(height_ratios=[2.4, 1], hspace=0.08,
                                          wspace=0.22))
for j, (title, U, thr, mean, key) in enumerate(panels):
    ax, bx = axes[0, j], axes[1, j]
    rej = U > thr
    ax.fill_between(xs, -9, 7, where=rej, color="0.88", lw=0)
    ax.plot(xs, mean_true, color="k", lw=0.9, label="$h(x,\\theta)$")
    if key != "A":
        ax.plot(xs, mean_post, color="k", lw=0.9, ls="--", label="$H_*(x,D)$")
        ax.scatter(x_tr, y_tr, s=7, color="k", marker="x", lw=0.6, zorder=3,
                   label="data $D$")
    ax.fill_between(xs, mean - np.sqrt(U), mean + np.sqrt(U), color=COL[key],
                    alpha=0.35, lw=0,
                    label={"A": "$\\pm\\sqrt{a_*}$", "T": "$\\pm\\sqrt{T_*}$",
                           "E": "$\\pm\\sqrt{E_*}$"}[key])
    ax.set_ylim(-9, 7)
    ax.set_title(title)
    ax.legend(loc="lower right", ncol=2, handlelength=1.4, columnspacing=0.8, fontsize=6.5,
              borderaxespad=0.2)
    ax.text(0.02, 0.93, "grey: reject", transform=ax.transAxes, fontsize=6.5,
            va="top", color="0.35")
    if j == 0:
        ax.set_ylabel("$y$")
        bx.set_ylabel("uncertainty")

    bx.fill_between(xs, 0, 6, where=rej, color="0.88", lw=0)
    for k2, U2 in (("A", A), ("E", E), ("T", T)):
        bx.plot(xs, U2, color=COL[k2], lw=1.6 if k2 == key else 0.7,
                alpha=1.0 if k2 == key else 0.55)
    bx.axhline(thr, color="k", lw=0.6, ls=":")
    bx.text(5.7, thr + 0.25, {"A": "$\\varepsilon$", "T": "$\\varepsilon$",
                              "E": "$\\delta$"}[key], ha="right", fontsize=7)
    bx.set_ylim(0, 6)
    bx.set_xlim(xs[0], xs[-1])
    bx.set_xlabel("$x$")

fig.savefig(FIG / "regression.pdf")
print("saved", FIG / "regression.pdf")
