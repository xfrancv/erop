# Experiments of the IJCAI-27 submission

All numbers, tables and figures of `ijcai2027/erop.tex` and
`ijcai2027/supplementary.tex` are produced by the scripts in this folder.
Everything is NumPy/SciPy/scikit-learn; no GPU and no training is needed.

## Prerequisite

The calibrated base classifiers of `../distr_shift_exact`:
`../distr_shift_exact/runs/<dataset>/eval_log_post.npz` (calibrated
`log p_tr(y|x)` of the evaluation pool, labels, training prior) and
`priors.txt` (only its `spike` row is used: it names the two classes with the
highest validation error). Produce them with
`../distr_shift_exact/run_base_pred_training.sh all`.

## Run

```bash
python labelshift.py --datasets all --jobs 8   # ~1 h on 8 cores (CIFAR-100 dominates)
python local.py --datasets all --mode real --jobs 4
python local.py --datasets all --mode synthetic --jobs 4
python fig_regression.py                       # Figure 1
python make_assets.py                          # tables/*.tex, figures/*.pdf, numbers.tex
cd ../../ijcai2027 && pdflatex erop && bibtex erop && pdflatex erop && pdflatex erop
```

`make_assets.py` also writes `tables/numbers.tex`, the LaTeX macros behind
every number quoted in the prose, and prints `CHECK ...` lines that verify the
qualitative statements of the text. Re-read those lines after any re-run.

## What each script does

| Script | Paper section | Content |
| --- | --- | --- |
| `fig_regression.py` | 5.1 | closed-form Bayesian linear regression, three accept/reject regions |
| `labelshift.py` | 5.2 | label-prior shift with exact inference over a finite prior (500 Dirichlet draws); arms `correct`, `cost`, `prior_center`, `prior_flat`, `posterior` |
| `local.py` | 5.3 | local benchmark: k-means cells, known reference conditional, conjugate Dirichlet learner with empirical-Bayes concentration; `--mode synthetic` is the well-specified control |
| `make_assets.py` | all | tables, figures, in-text numbers, claim checks |

## Differences from `../distr_shift_exact`

* The prior set has 500 atoms drawn from `Dir(20 * spike prior)` instead of 6-8
  hand-built priors; `theta_*` is drawn uniformly from the atoms. With the
  small hand-built set the realized regret was within noise of zero on five of
  the eight datasets.
* The pooled budget is 20,000 queries per adaptation size (was 2,000).
* Ties are broken at random for every score (was: epistemic ties broken by
  total uncertainty).
* General loss matrices; additional scores (mutual information, Brier
  epistemic, mismatched 0/1 epistemic); misspecified arms evaluated against a
  fixed comparator (true-prior plug-in on the calibrated posterior).
