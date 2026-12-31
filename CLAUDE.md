# CLAUDE.md

Guidance for Claude when working in this repository. Subprojects may have their own
`CLAUDE.md` (e.g. `code/distr_shift/CLAUDE.md`); inside them, that file takes precedence.

## Rules

* Never use git without explicitly asking the user for permission.
* Never modify `TODO.md` files, or files in `tasks/` directories, unless explicitly asked.
* `aaai2027/`, `icml2026/` and `arxiv/` are records of past versions (submissions, reviews,
  rebuttals). Read them; do not edit them unless asked.
* Do not write text for the paper (not even a first draft). IJCAI allows AI only to polish
  text the authors wrote. Give analysis, bullet points, comments or polishing instead.
* AI-assisted code, experiments, analyses and proofs must be labelled in the paper and
  described in its "Use of AI" statement. Remind the user when such work enters the paper.
* Never invent references or numbers. Verify a reference against the actual work.

## What this is

Papers and research code on **epistemic reject-option prediction**: a predictor that
abstains when its *expected regret* (excess loss over the Bayes-optimal predictor that
knows the true parameter) is high, rather than when its total uncertainty is high.

**Current target: IJCAI 2027 main track.** Abstract due 4 January 2027, full paper with
appendix 11 January 2027 (both 23:59 AoE). Earlier versions were rejected at ICML 2026
and AAAI-27.

## Layout

| Path | Content |
| --- | --- |
| `ijcai2027/` | **Active paper**: `erop.tex`, `supplementary.tex`, `macros.tex`. `ijcai27.*` are the template files. |
| `ijcai2027/tables/`, `ijcai2027/figures/` | **Generated** by `code/ijcai2027/`; never edit by hand |
| `code/ijcai2027/` | Experiments of the active paper; see its `README.md` |
| `code/distr_shift_exact/` | Exact label-shift inference; its `runs/` hold the calibrated classifiers that `code/ijcai2027/` reads |
| `code/distr_shift/` | Older MCMC-based label-shift code |
| `code/aaai2027/`, `code/icml_2025/`, `code/aaai_2025/`, `code/bayesian_regression/` | Code of earlier versions |
| `aaai2027/`, `icml2026/` | Earlier submissions; reviews in `reviews/` |
| `aaai2027/plan_how_to_improve_the_paper.md` | Revision plan written after the AAAI reviews |
| `arxiv/v1`, `arxiv/v2` | Public preprint (arXiv:2511.04855), same title as the submission |
| `3985_Evaluating_Epistemic_Unce.pdf` | Our related paper, accepted at NeurIPS 2026 |
| `sandbox/` | Scratch experiments, gitignored |

## Commands

```bash
# experiments (NumPy/SciPy/scikit-learn only, no GPU); run from code/ijcai2027/
python labelshift.py --datasets all --jobs 8      # ~1 h on 8 cores
python local.py --datasets all --mode real --jobs 4
python local.py --datasets all --mode synthetic --jobs 4
python fig_regression.py                          # Figure 1
python make_assets.py                             # tables, figures, tables/numbers.tex

# paper; run from ijcai2027/
pdflatex erop && bibtex erop && pdflatex erop && pdflatex erop
```

There is no test suite for `code/ijcai2027/`. `code/distr_shift_exact/selftest.py`
brute-force checks the exact inference and needs no data.

## Conventions

* **Numbers in the prose are macros** from `tables/numbers.tex` (e.g. `\winCorrT`), written
  by `make_assets.py`. To change a number, change the experiment and regenerate. Then re-read
  the `CHECK ...` lines it prints, which test the qualitative claims in the text.
* `code/ijcai2027/results/` is gitignored; back it up before a re-run overwrites it.
* `erop.tex` and `supplementary.tex` use `\bibliography{erop}`, i.e. `ijcai2027/erop.bib`.
  That file was missing on 31 December 2026. `ijcai27.bib` is only the template's example.

Notation (keep it consistent across paper and code):

| Symbol | Meaning | Name in code |
| --- | --- | --- |
| `T_*` | total uncertainty: posterior expected loss of the Bayesian prediction | `T` |
| `A_*` | aleatoric: expected loss of the predictor that knows theta | `A` |
| `E_* = T_* - A_*` | epistemic: expected regret | `E` |
| `epsilon`, `delta` | rejection costs: tolerated loss, tolerated excess loss | |
| AuRC, AuReC | area under the risk-coverage and regret-coverage curve (lower is better) | `aurc`, `aurec` |

Other scores in the code: `MI` mutual information, `BR` Brier epistemic uncertainty, `E01`
0/1-loss epistemic uncertainty, `MAP` plug-in rule, `COUNT` inverse number of training examples.

## Submission constraints (IJCAI 2027)

* At most 7 pages of body including figures and tables, plus 2 pages for references. The
  ethics and Use of AI statements may go on either. Overlength papers and changed margins or
  font sizes are rejected without review.
* Double-blind: no author names, funding, identifying paths or URLs in the PDF, its metadata,
  the supplement or the code. Cite our own work in the third person. Do not ship `CLAUDE.md`,
  reviews or `.git` in the supplementary archive.
* Keep `\linenumbers` on for the submission.

## What reviewers objected to

Check every change to the paper against these recurring points:

1. **Novelty:** the optimality result is one line, and the excess-risk decomposition is known.
   Do not make "first" claims.
2. **Circular evaluation:** each selector wins the metric built from its own score.
3. **Why epistemic only?** The practical benefit was not shown.
4. **Setting:** label shift has one global parameter, while the motivation is local.
5. **Baselines and misspecification:** compare with other epistemic scores, and report
   where the method fails.

The NeurIPS paper already covers the regret task as an evaluation, and the family
`(1-lambda) A + lambda E`. State clearly what the active paper adds to it.
