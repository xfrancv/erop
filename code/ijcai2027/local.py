"""Local-epistemic-uncertainty benchmark with a known reference distribution.

The label-shift benchmark has a single global parameter.  Here the parameter is
local: the input space of each dataset is quantised into ``K`` cells (k-means
on the outputs of the pretrained network), the *population* is the empirical
distribution of the evaluation pool, so the true conditional ``p*(y | cell)``
is known exactly, and a learner sees ``m`` labelled examples whose inputs come
from a tilted (imbalanced) training distribution.  The learner is the conjugate
model ``theta_cell ~ Dir(a 1)`` with ``a`` chosen by empirical Bayes on the
training set, so its posterior is exact.

Because the reference is known, the risk and the regret of every cell are
computed in closed form and the selective curves carry no label noise.

``--mode synthetic`` replaces the reference by a draw from the model's own
prior (a fully well-specified control).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import gammaln
from sklearn.cluster import KMeans

from labelshift import DATASETS, OUT, load_run, loss_matrix

SIGMA_TILT = 1.5        # log-normal tilt of the training input distribution
PER_CELL = (2, 10, 50)  # average number of labels per cell
REPS = 50
N_POST = 1000           # posterior samples per cell (Dirichlet, exact sampler)
A_GRID = np.logspace(-2, 1, 13)
GRIDK = 1000
SCORES = ("T", "E", "A", "MI", "BR", "E01", "COUNT", "RANDOM")
A_SYNTH = 0.3


def entropy(p, axis=-1):
    return -(p * np.log(np.maximum(p, 1e-300))).sum(axis=axis)


def eb_alpha(counts):
    """Symmetric Dirichlet concentration maximising the marginal likelihood."""
    n = counts.sum(axis=1)
    Y = counts.shape[1]
    best, best_a = -np.inf, A_GRID[0]
    for a in A_GRID:
        ll = (gammaln(Y * a) - gammaln(Y * a + n)).sum() \
            + (gammaln(a + counts) - gammaln(a)).sum()
        if ll > best:
            best, best_a = ll, a
    return float(best_a)


def area(score, tie, w, val):
    """Area under the selective curve of ``val`` (weights ``w``), exact in the
    coverage: cells are accepted in ascending score order, the cell at the
    boundary fractionally."""
    o = np.lexsort((tie, score))
    w, val = w[o], val[o]
    M = np.cumsum(w)
    R = np.cumsum(w * val)
    kap = np.arange(1, GRIDK + 1) / GRIDK * M[-1]
    j = np.minimum(np.searchsorted(M, kap, side="left"), len(M) - 1)
    Mp = np.where(j > 0, M[j - 1], 0.0)
    Rp = np.where(j > 0, R[j - 1], 0.0)
    curve = (Rp + (kap - Mp) * val[j]) / kap
    return curve.mean(), curve


def run_dataset(args):
    ds, mode, seed = args
    log_post, y, _, _, hard = load_run(ds)
    N, Y = log_post.shape
    P = np.exp(log_post)
    K = int(np.clip(N // 100, 30, 300))
    km = KMeans(n_clusters=K, n_init=3, random_state=seed).fit(P)
    cell = km.labels_
    w = np.bincount(cell, minlength=K) / N                 # test mass of cells
    ref = np.zeros((K, Y))
    np.add.at(ref, (cell, y), 1.0)
    ref /= ref.sum(axis=1, keepdims=True)                  # p*(y | cell)

    rng = np.random.default_rng([seed, DATASETS.index(ds), 7])
    tilt = np.exp(SIGMA_TILT * rng.standard_normal(K))
    p_train = w * tilt / (w * tilt).sum()

    out = dict(dataset=ds, mode=mode, K=K, Y=Y, N=int(N), reps=REPS,
               sigma_tilt=SIGMA_TILT, hard_classes=hard, losses={})
    for kind in ("01", "cost"):
        L = loss_matrix(kind, Y, hard)
        res_m = {}
        for pc in PER_CELL:
            m = pc * K
            acc = {s: {"naurec": [], "naurc": [], "aurec": []} for s in SCORES}
            extra = {"alpha": [], "regret_full": [], "pred_full": [],
                     "risk_full": [], "bayes_risk": []}
            cal_real, cal_pred, cal_thr = [], [], []
            for rep in range(REPS):
                r = np.random.default_rng([seed, DATASETS.index(ds), pc, rep,
                                           kind == "cost"])
                if mode == "synthetic":
                    truth = r.dirichlet(np.full(Y, A_SYNTH), size=K)
                    truth = np.maximum(truth, 1e-12)
                    truth /= truth.sum(1, keepdims=True)
                else:
                    truth = ref
                cells = r.choice(K, size=m, p=p_train)
                counts = np.zeros((K, Y))
                u = r.random(m)
                cdf = np.cumsum(truth, axis=1)
                labs = np.minimum((u[:, None] > cdf[cells]).sum(axis=1), Y - 1)
                np.add.at(counts, (cells, labs), 1.0)
                a = A_SYNTH if mode == "synthetic" else eb_alpha(counts)

                g = r.standard_gamma(a + counts[:, None, :], size=(K, N_POST, Y))
                g = np.maximum(g, 1e-300)
                th = g / g.sum(axis=2, keepdims=True)       # (K, S, Y)
                pbar = (a + counts) / (Y * a + counts.sum(1, keepdims=True))

                risk_bar = pbar @ L
                H = risk_bar.argmin(axis=1)
                T = risk_bar.min(axis=1)
                A = (th @ L).min(axis=2).mean(axis=1)
                E = np.maximum(T - A, 0.0)
                MI = np.maximum(entropy(pbar) - entropy(th).mean(axis=1), 0.0)
                BR = ((th - pbar[:, None, :]) ** 2).sum(axis=2).mean(axis=1)
                E01 = np.maximum(th.max(axis=2).mean(axis=1) - pbar.max(axis=1), 0.0)
                sc = dict(T=T, E=E, A=A, MI=MI, BR=BR, E01=E01,
                          COUNT=1.0 / (1.0 + counts.sum(axis=1)),
                          RANDOM=r.random(K))

                tr = truth @ L                              # (K, A) true risks
                risk = tr[np.arange(K), H]
                regret = risk - tr.min(axis=1)
                tie = r.random(K)
                full_reg = float(w @ regret)
                full_risk = float(w @ risk)
                orc_reg, _ = area(regret, tie, w, regret)
                orc_risk, _ = area(risk, tie, w, risk)
                for s in SCORES:
                    a_reg, c_reg = area(sc[s], tie, w, regret)
                    a_risk, _ = area(sc[s], tie, w, risk)
                    if s == "RANDOM":          # expected curve of a random order
                        a_reg, a_risk = full_reg, full_risk
                    acc[s]["aurec"].append(a_reg)
                    acc[s]["naurec"].append((a_reg - orc_reg) / max(full_reg - orc_reg, 1e-12))
                    acc[s]["naurc"].append((a_risk - orc_risk) / max(full_risk - orc_risk, 1e-12))
                    if s == "E":
                        cal_real.append(c_reg)
                        cal_pred.append(area(E, tie, w, E)[1])
                        o = np.lexsort((tie, E))
                        Mo = np.cumsum(w[o])
                        kap = np.arange(1, GRIDK + 1) / GRIDK
                        jj = np.minimum(np.searchsorted(Mo, kap), K - 1)
                        cal_thr.append(E[o][jj])
                extra["alpha"].append(a)
                extra["regret_full"].append(full_reg)
                extra["pred_full"].append(float(w @ E))
                extra["risk_full"].append(full_risk)
                extra["bayes_risk"].append(float(w @ tr.min(axis=1)))

            def ms(v):
                v = np.asarray(v, float)
                return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))]

            cell_res = {"scores": {s: {k: ms(v) for k, v in d.items()}
                                   for s, d in acc.items()}}
            for s in SCORES:      # paired win rate of E against each score
                d = np.array(acc[s]["aurec"]) - np.array(acc["E"]["aurec"])
                cell_res["scores"][s]["E_better_frac"] = float((d > 0).mean())
            cell_res.update({k: ms(v) for k, v in extra.items()})
            sub = np.arange(9, GRIDK, 10)
            cell_res["calib"] = dict(
                coverage=((sub + 1) / GRIDK).tolist(),
                realized=np.mean(cal_real, axis=0)[sub].tolist(),
                predicted=np.mean(cal_pred, axis=0)[sub].tolist(),
                threshold=np.mean(cal_thr, axis=0)[sub].tolist())
            res_m[str(pc)] = cell_res
        out["losses"][kind] = res_m
        print(f"[{ds}/{mode}] loss {kind} done", flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / f"local_{mode}_{ds}.json").write_text(json.dumps(out))
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["all"])
    ap.add_argument("--mode", default="real", choices=["real", "synthetic"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    dss = DATASETS if a.datasets == ["all"] else a.datasets
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for ds in ex.map(run_dataset, [(d, a.mode, a.seed) for d in dss]):
            print("finished", ds, flush=True)


if __name__ == "__main__":
    main()
