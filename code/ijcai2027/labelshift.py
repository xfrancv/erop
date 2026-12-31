"""Label-prior-shift benchmark for the IJCAI-27 submission.

Builds on the calibrated posteriors written by
``code/distr_shift_exact/base_predictor_training.py`` (``eval_log_post.npz``)
and keeps that pipeline's exact, sampler-free inference, with four changes:

* **Richer finite prior.**  The parameter prior is the empirical distribution
  of ``C`` draws from ``Dir(s * center)``; the true test prior ``theta_*`` is
  drawn uniformly from the same finite set, so the model is well specified and
  every posterior quantity is an exact finite sum.
* **General loss.**  All quantities are computed for a loss matrix
  ``L[y, a]`` (0/1 or class-dependent costs).
* **More scores.**  Besides total / epistemic / aleatoric uncertainty of the
  evaluated loss: mutual information (the log-loss epistemic uncertainty), the
  Brier epistemic uncertainty, and the 0/1 epistemic uncertainty when the
  evaluated loss is cost-sensitive.
* **Misspecification with a fixed comparator.**  The model may use a wrong
  prior set or a distorted label posterior; the regret is always measured
  against the plug-in rule at the true ``theta_*`` built on the calibrated
  posterior, with the real labels.

Usage::

    python labelshift.py --datasets all --jobs 8
"""

from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "distr_shift_exact" / "runs"
OUT = HERE / "results"

DATASETS = ["bloodmnist", "cifar10", "cifar100", "dermamnist", "fashion_mnist",
            "organamnist", "organsmnist", "tissuemnist"]
SIZES = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500)
C_PRIORS = 500          # atoms of the finite parameter prior
CONCENTRATION = 20.0    # total Dirichlet concentration s
BUDGET = 20000          # pooled triplets per adaptation size
N_MIN = 200             # minimum number of trials per adaptation size
BOOT = 200              # bootstrap replicates (trial = resampling unit)
COST_HARD = 10.0        # cost of misclassifying one of the two hard classes
THETA_FLOOR = 1e-12
GRID = 200              # stored curve resolution

SCORES = ("T", "E", "A", "MI", "BR", "E01", "MAP", "TRAIN", "RANDOM")


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def load_run(ds: str):
    z = np.load(RUNS / ds / "eval_log_post.npz", allow_pickle=True)
    log_post = np.asarray(z["log_post"], float)
    y = np.asarray(z["y"]).astype(int)
    train_prior = np.asarray(z["train_prior"], float)
    spike, hard = None, None
    for line in (RUNS / ds / "priors.txt").read_text().splitlines():
        if line.startswith("#"):
            continue
        parts = line.split("\t")
        if parts[1].startswith("spike"):
            spike = np.array(parts[3].split(), float)
            hard = [int(v) for v in re.findall(r"\d+", parts[1].split("classes")[1])]
    assert spike is not None, f"no spike prior in {ds}"
    return log_post, y, train_prior, spike / spike.sum(), hard


def dirichlet_set(center: np.ndarray, s: float, C: int, rng) -> np.ndarray:
    th = rng.dirichlet(s * center, size=C)
    th = np.maximum(th, THETA_FLOOR)
    return th / th.sum(axis=1, keepdims=True)


def loss_matrix(kind: str, Y: int, hard) -> np.ndarray:
    L = 1.0 - np.eye(Y)
    if kind == "cost":
        L[hard, :] *= COST_HARD      # L[y, a] = c_y 1{y != a}
    return L


# --------------------------------------------------------------------------
# exact inference for one trial
# --------------------------------------------------------------------------

def entropy(p, axis=-1):
    return -(p * np.log(np.maximum(p, 1e-300))).sum(axis=axis)


def infer_trial(P_model, W, L, q_idx):
    """Exact posterior quantities for the queries ``q_idx`` of one trial.

    ``P_model`` (n, Y): the model's ``p_tr(y | x_i)``;  ``W`` (C, Y):
    ``theta_c / p_tr``.  Uniform prior over the ``C`` atoms.  The posterior
    ``p(theta | x_i, D^(i))`` is proportional to ``prod_j w(x_j, theta)`` over
    all ``n`` examples of the trial and hence the same for every query.
    """
    w = P_model @ W.T                                   # (n, C)
    logw = np.log(np.maximum(w, 1e-300))
    S = logw.sum(axis=0)                                # (C,)
    pi = np.exp(S - S.max())
    pi /= pi.sum()                                      # p(theta | x, D)

    q = P_model[q_idx, None, :] * W[None, :, :] / w[q_idx][:, :, None]  # (k,C,Y)
    pbar = np.einsum("c,kcy->ky", pi, q)                # p(y | x, D)

    # evaluated loss
    risk_bar = pbar @ L                                 # (k, A)
    H = risk_bar.argmin(axis=1)
    T = risk_bar.min(axis=1)
    risk_th = q @ L                                     # (k, C, A)
    a_th = risk_th.min(axis=2)                          # (k, C)
    A = a_th @ pi
    E = np.maximum(T - A, 0.0)

    # loss-agnostic epistemic scores
    MI = np.maximum(entropy(pbar) - entropy(q) @ pi, 0.0)
    BR = np.einsum("c,kc->k", pi, ((q - pbar[:, None, :]) ** 2).sum(axis=2))
    E01 = np.maximum(q.max(axis=2) @ pi - pbar.max(axis=1), 0.0)

    # MAP plug-in: adaptation-only posterior p(theta | D^(i))
    g = S[None, :] - logw[q_idx]
    c_map = g.argmax(axis=1)
    rows = np.arange(len(q_idx))
    map_pred = risk_th[rows, c_map].argmin(axis=1)
    map_unc = a_th[rows, c_map]
    return dict(H=H, T=T, A=A, E=E, MI=MI, BR=BR, E01=E01,
                map_pred=map_pred, map_unc=map_unc)


def plugin(P, wvec, L):
    q = P * wvec[None, :]
    q /= q.sum(axis=1, keepdims=True)
    r = q @ L
    return r.argmin(axis=1), r.min(axis=1)


# --------------------------------------------------------------------------
# one (dataset, arm, loss, m) cell
# --------------------------------------------------------------------------

def run_cell(m, rng, P_true, P_model, y_eval, by_class, train_prior,
             theta_true, theta_model, L):
    Y = P_true.shape[1]
    N = int(min(BUDGET, max(N_MIN, np.ceil(BUDGET / (m + 1)))))
    k = int(min(m + 1, np.ceil(BUDGET / N)))
    W_model = theta_model / train_prior[None, :]
    ones = np.ones(Y)

    cols = {s: [] for s in SCORES}
    loss = {"bayes": [], "map": [], "train": [], "oracle": []}
    trial_id = []
    for j in range(N):
        th_star = theta_true[rng.integers(len(theta_true))]
        cls = rng.choice(Y, size=m + 1, p=th_star)
        idx = np.array([by_class[c][rng.integers(len(by_class[c]))] for c in cls])
        yy = y_eval[idx]
        q_idx = np.arange(k)        # examples are i.i.d.: a prefix is a uniform subsample

        inf = infer_trial(P_model[idx], W_model, L, q_idx)
        # fixed comparator: plug-in at the true prior on the *calibrated* posterior
        st_pred, _ = plugin(P_true[idx[:k]], th_star / train_prior, L)
        tr_pred, tr_unc = plugin(P_model[idx[:k]], ones, L)

        yq = yy[:k]
        loss["bayes"].append(L[yq, inf["H"]])
        loss["map"].append(L[yq, inf["map_pred"]])
        loss["train"].append(L[yq, tr_pred])
        loss["oracle"].append(L[yq, st_pred])
        for s in ("T", "E", "A", "MI", "BR", "E01"):
            cols[s].append(inf[s])
        cols["MAP"].append(inf["map_unc"])
        cols["TRAIN"].append(tr_unc)
        cols["RANDOM"].append(rng.random(k))
        trial_id.append(np.full(k, j))

    cols = {s: np.concatenate(v) for s, v in cols.items()}
    loss = {s: np.concatenate(v) for s, v in loss.items()}
    trial_id = np.concatenate(trial_id)
    return cols, loss, trial_id, N, k


def curves(score, tie, own_loss, oracle_loss):
    order = np.lexsort((tie, score))
    kk = np.arange(1, len(score) + 1)
    risk = np.cumsum(own_loss[order]) / kk
    regret = np.cumsum((own_loss - oracle_loss)[order]) / kk
    return risk, regret, order


def summarize(cols, loss, trial_id, N, k, rng):
    """Point estimates, paired trial-level bootstrap, and calibration curves."""
    B = len(trial_id)
    tie = rng.random(B)                      # random tie-breaking for every score
    own = {s: "bayes" for s in SCORES}
    own["MAP"], own["TRAIN"] = "map", "train"

    def scal(sel):
        out = {}
        for s in SCORES:
            risk, regret, _ = curves(cols[s][sel], tie[sel], loss[own[s]][sel],
                                     loss["oracle"][sel])
            out[s] = (regret.mean(), risk.mean(), regret[-1], risk[-1],
                      regret[int(np.ceil(0.8 * len(regret))) - 1])
        return out

    allsel = np.arange(B)
    pt = scal(allsel)
    res = {"scores": {s: dict(aurec=pt[s][0], aurc=pt[s][1], regret_full=pt[s][2],
                              risk_full=pt[s][3], regret_at_80=pt[s][4])
                      for s in SCORES}}

    # trial-level bootstrap; all scores share the resampled trials (paired)
    starts = np.arange(N) * k
    draws = {s: [] for s in SCORES}
    for _ in range(BOOT):
        tr = rng.integers(0, N, size=N)
        sel = (starts[tr][:, None] + np.arange(k)[None, :]).ravel()
        b = scal(sel)
        for s in SCORES:
            draws[s].append(b[s][0])
    draws = {s: np.array(v) for s, v in draws.items()}
    for s in SCORES:
        res["scores"][s]["aurec_ci"] = [float(np.quantile(draws[s], 0.025)),
                                        float(np.quantile(draws[s], 0.975))]
        d = draws[s] - draws["E"]            # > 0: epistemic score is better
        res["scores"][s]["minus_E_ci"] = [float(np.quantile(d, 0.025)),
                                          float(np.quantile(d, 0.975))]
        res["scores"][s]["E_better_frac"] = float((d > 0).mean())

    # calibration of the epistemic score: predicted vs realized selective regret
    risk, regret, order = curves(cols["E"], tie, loss["bayes"], loss["oracle"])
    kk = np.arange(1, B + 1)
    pred = np.cumsum(cols["E"][order]) / kk
    thr = np.maximum.accumulate(cols["E"][order])
    g = np.unique(np.linspace(1, B, GRID).astype(int)) - 1
    res["calib"] = dict(coverage=((g + 1) / B).tolist(),
                        realized=regret[g].tolist(), predicted=pred[g].tolist(),
                        threshold=thr[g].tolist())
    # reliability: 10 equal-mass bins of the positive scores
    e = cols["E"]
    d = loss["bayes"] - loss["oracle"]
    o = np.argsort(e)
    bins = np.array_split(o, 10)
    res["reliability"] = dict(pred=[float(e[b].mean()) for b in bins],
                              real=[float(d[b].mean()) for b in bins])
    res["mean_T"] = float(cols["T"].mean())
    res["mean_A"] = float(cols["A"].mean())
    res["mean_E"] = float(cols["E"].mean())
    res["frac_E_zero"] = float((cols["E"] <= 1e-12).mean())
    # stored curves for the figures
    res["curves"] = {}
    for s in ("T", "E", "MI", "A"):
        rk, rg, _ = curves(cols[s], tie, loss["bayes"], loss["oracle"])
        res["curves"][s] = dict(risk=rk[g].tolist(), regret=rg[g].tolist())
    return res


# --------------------------------------------------------------------------
# arms
# --------------------------------------------------------------------------

ARMS = {
    # name: (loss, model prior, posterior temperature)
    "correct":      ("01",   "true",  1.0),
    "cost":         ("cost", "true",  1.0),
    "prior_center": ("01",   "train", 1.0),   # prior centred on the training prior
    "prior_flat":   ("01",   "flat",  1.0),   # Dir(1, ..., 1)
    "posterior":    ("01",   "true",  0.5),   # overconfident label posterior
}


def run_dataset(args):
    ds, arms, sizes, seed = args
    t0 = time.time()
    log_post, y, train_prior, spike, hard = load_run(ds)
    Y = log_post.shape[1]
    P_true = np.exp(log_post)
    P_true /= P_true.sum(axis=1, keepdims=True)
    by_class = [np.flatnonzero(y == c) for c in range(Y)]
    m_max = len(y) // 10
    sizes = [m for m in sizes if m <= m_max]

    rng0 = np.random.default_rng([seed, DATASETS.index(ds)])
    theta_true = dirichlet_set(spike, CONCENTRATION, C_PRIORS, rng0)
    sets = {"true": theta_true,
            "train": dirichlet_set(train_prior, CONCENTRATION, C_PRIORS, rng0),
            "flat": dirichlet_set(np.ones(Y) / Y, float(Y), C_PRIORS, rng0)}

    out = dict(dataset=ds, num_classes=Y, eval_size=int(len(y)),
               eval_error=float((P_true.argmax(1) != y).mean()),
               hard_classes=hard, sizes=sizes, C=C_PRIORS, s=CONCENTRATION,
               budget=BUDGET, n_min=N_MIN, boot=BOOT, cost_hard=COST_HARD,
               arms={})
    for arm in arms:
        kind, prior, temp = ARMS[arm]
        L = loss_matrix(kind, Y, hard)
        if temp == 1.0:
            P_model = P_true
        else:
            lp = log_post / temp
            lp -= lp.max(axis=1, keepdims=True)
            P_model = np.exp(lp)
            P_model /= P_model.sum(axis=1, keepdims=True)
        cells = {}
        for m in sizes:
            rng = np.random.default_rng([seed, DATASETS.index(ds),
                                         list(ARMS).index(arm), m])
            cols, loss, tid, N, k = run_cell(m, rng, P_true, P_model, y, by_class,
                                             train_prior, theta_true, sets[prior], L)
            cells[str(m)] = summarize(cols, loss, tid, N, k, rng)
            cells[str(m)]["n_trials"] = N
            cells[str(m)]["per_trial"] = k
        out["arms"][arm] = cells
        print(f"[{ds}] arm {arm} done ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"labelshift_{ds}.json").write_text(json.dumps(out))
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["all"])
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--sizes", nargs="*", type=int, default=list(SIZES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    dss = DATASETS if a.datasets == ["all"] else a.datasets
    jobs = [(ds, a.arms, a.sizes, a.seed) for ds in dss]
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for ds in ex.map(run_dataset, jobs):
            print("finished", ds, flush=True)


if __name__ == "__main__":
    main()
