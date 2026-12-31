a# Revision plan for "Epistemic Reject Option Prediction"

## Where the paper stands

The scores were 4, 4, 3, 5 and 5, plus an AI review, so this is a clear reject. Every reviewer liked the motivation: the MRI example, the split between "reject because data is scarce" and "reject because the input is ambiguous", and the regret-based formulation. They rejected the paper for four reasons that keep coming up:

| # | Weakness | Raised by |
|---|---|---|
| W1 | **Limited novelty.** Theorem 1 follows in one line from E = T − A\*, because A\* does not depend on ŷ. Excess-risk decompositions are already known. The "first framework" claim is false. | 7RUA, 7pq5, b9hk, wdWz, AI |
| W2 | **The evaluation is circular.** Each selector wins the metric built from its own score. No downstream benefit is shown. | b9hk (main reason), wdWz, JmJM, 7RUA |
| W3 | **Real-data setting doesn't match the motivation.** In label-prior shift, θ is a single global quantity, not local to "regions with little training data". | 7RUA, JmJM, b9hk |
| W4 | **Missing baselines.** The only comparison is against total uncertainty. Missing: MI/BALD, EPKL, variance, ensemble disagreement, DEUP, MSP/Chow, SAT, Deep Gamblers. | wdWz, 7pq5 |

There are also rigour problems (mostly from the AI review), a promised contribution that is never delivered, and presentation issues.

---

## A. Must do: reposition the contribution and strengthen the theory (W1)

1. **Remove every priority claim**, in the introduction, contribution 1, related work and the conclusion. Cite and set yourself apart from the closest work:
   - Senge et al. 2014 (rejection that separates aleatoric and epistemic uncertainty)
   - Schweighofer et al. 2023 (epistemic uncertainty used for selective prediction)
   - Nagaraj et al. 2025 (abstaining because of data-induced regret)
   - Excess-risk and Bregman decompositions: Gruber & Buettner, Kotelevskii et al., Hofman et al., Lahlou et al. (DEUP)
   - Mucsányi et al. 2024 (benchmarking uncertainty disentanglement); check this reference before citing it.

2. **Say openly that E\*(x,D) is the expected value of perfect information (EVPI) about θ at x** (Raiffa & Schlaifer). Reviewers will notice this anyway. Stating it up front makes the framing more principled, and it ties directly to the data-acquisition experiment in C1.

3. **Stop presenting Theorem 1 as the technical core.** Call it a lemma or proposition. Then add results that are not immediate. Candidates:
   - **Equivalence of formulations for the epistemic case.** Show that the cost-based, bounded-regret and bounded-coverage formulations all lead to thresholding E\*. This extends Franc, Prusa & Voráček (2023). It also answers 7pq5's question about how δ is chosen, because δ can be set to hit a target coverage. E\* is computable from unlabeled data, so no labels are needed for that.
   - **A calibration guarantee.** Under a well-specified model, the tower property gives that the expected regret on accepted inputs is at most δ. State it precisely: it is a posterior expectation, not a worst case (AI review). Then test it empirically (see C3).
   - **Asymptotics.** As m → ∞, E\* → 0 (O(1/m) in regular models), so coverage of the epistemic rule tends to 1. Coverage of the Bayesian rule tends to the coverage of Chow's rule.

4. **Prove contribution 2 in the main text or drop it.** To prove it:
   - Generalise the action space to 𝒜 ≠ 𝒴 so that probabilistic predictions are allowed.
   - Give one proposition that lists, per loss: log loss → mutual information; Brier → expected squared deviation of the class probabilities; squared loss → variance; **0/1 loss → E\* = E_θ[max_y p(y|x,θ)] − max_y p(y|x,D)**; cost-sensitive loss → the corresponding gap.
   - Credit the cases that are already known. Present the 0/1 and cost-sensitive cases as the new ones. They are what the experiments actually use, and they differ from MI. That difference is what makes the baseline comparison in B1 meaningful.

## B. Must do: baselines and a non-circular comparison (W4, W2)

1. **Compare against other epistemic scores on AuReC:** MI/BALD, EPKL, variance of class probabilities, ensemble disagreement, DEUP, and Senge et al. Theory (A4) predicts that MI is optimal for log loss but not for 0/1 loss. If E\* beats MI on 0/1 regret and on cost-sensitive regret, that is a finding the definitions do not settle in advance, and it directly answers wdWz's question.
2. **Compare against total-uncertainty selective classifiers:** MSP/Chow plug-in, plus one learned selector (SAT or Deep Gamblers). For regression (7pq5), add MC dropout, ensembles and a BNN as alternative posterior approximations. Explain briefly why CQR and conformal methods answer a different question (marginal coverage of intervals rather than abstention based on epistemic uncertainty), or include one as a reference point.
3. **Add a cost-sensitive loss experiment** with asymmetric false-negative/false-positive costs on the medical datasets (AI review). This shows why a loss-aware score matters, which loss-agnostic scores like MI cannot capture.

## C. Must do: experiments that show practical value (W2, W3)

1. **Data acquisition: "label the rejected inputs, retrain, compare".** Requested by b9hk, the AI review and wdWz. Take the inputs each selector rejects (E\*, T\*, MI, random), label them and add them to D. Then measure the drop in test regret or error and in future rejection rates. The claim to test: rejections by E\* help more, while rejections by T\* are padded with ambiguous inputs. This fits the EVPI framing from A2.
2. **A triage experiment that matches the MRI story.** MedMNIST+ comes at resolutions 28, 64, 128 and 224. Use them as two remedies:
   - "Acquire a better scan" = replace the input with its higher-resolution version.
   - "Collect more data" = enlarge the training set.

   Route each selector's rejections to each remedy and measure the gain. If the epistemic rejections benefit mostly from more data, and the extra rejections made only by T\* benefit mostly from higher resolution, the introduction's argument is shown directly.
3. **Check calibration of E\*.** Plot predicted E\* against realized regret, and check whether the regret on accepted inputs stays at or below δ. Run this under correct and misspecified models. Whether the regret estimate is accurate is not settled by how the selectors are defined, and the same experiment answers JmJM's question about robustness.
4. **Add a benchmark with local epistemic uncertainty and an exact oracle (W3).** Proposal, a semi-synthetic setup on real inputs:
   - Freeze features from a pretrained network and fix a "true" last-layer θ\*, for example logistic regression fit on the full dataset.
   - Resample labels y ~ p(y|x,θ\*). The oracle h(x,θ\*) and the regret are then known exactly.
   - Learn from small or imbalanced subsets with some subgroups or classes held out, using last-layer Laplace or HMC.

   Here epistemic uncertainty really is local, which is what 7RUA and JmJM asked for. Keep label shift as a second benchmark and describe it honestly as the global-θ case.
5. **Scalability (JmJM):** report runtimes with last-layer Laplace, ensembles or MC dropout on a larger backbone.

## D. Rigour fixes to the existing label-shift experiment

1. **Posterior mismatch (AI review).** Equation (4) integrates over p(θ|x,D), but the implementation uses p(θ|D). Under label shift, x carries information about θ. Either:
   - (a) compute p(θ|x,D) exactly. This is cheap: reweight the MCMC samples with w_i ∝ Σ_y p_tr(y|x) θ_{i,y} / p_tr(y), or
   - (b) restate the framework explicitly as a cut posterior.

   (a) is cleaner. Note that H\* and T\* then change too.
2. **Fixed oracle in the ablation.** The comparator ĥ(x,θ) is built from the learned posterior, so in Table 2 the target moves between settings (e.g. CIFAR-100: 21.0 → 14.7). Keep the comparator fixed. Better still, resample labels from the calibrated model so the true p(y|x) is known. "Uncalibrated" then becomes a genuine misspecification against a fixed truth.
3. **Coverage normalization.** The paper divides by K·l, not by the number of accepted inputs. Switch to the standard selective regret/risk, or rename the metric, and check which definition the code actually uses.
4. **Statistics:** report MCMC sample counts, burn-in, R-hat and ESS. Use paired tests (e.g. Wilcoxon over test priors), especially for differences as tiny as OrganAMNIST's.
5. **Test-prior design.** β\* is tuned to put mass on confusable, high-error classes, which can look cherry-picked. Add results with a generic β\* as a sensitivity analysis. An earlier finding is relevant: a sparse test-prior Dirichlet improves calibration of the epistemic score but badly hurts the Bayesian decision on CIFAR-100. Report that trade-off openly rather than leave reviewers to find it.
6. **Be honest about Table 2.** Under prior misspecification the epistemic rule often loses badly (Tissue, OrganS and CIF-10 at 0–10 % wins). Discuss it, and offer a fix: the prior-robustness experiment in D8.
7. **Remove "consistently better".** It is contradicted by BloodMNIST at m=1 and by win rates of 65–70 %.
8. **Prior-robustness experiment: empirical-Bayes and hierarchical priors on θ.** Addresses JmJM ("robustness to misspecification") and wdWz ("misspecification glossed over"), and answers "where does the correct prior come from?".
   - **Why the epistemic rule fails today.** The misspecified prior in Table 2 (uniform Dir, Σβ = 20) has the wrong mean but is just as confident as the true prior. The posterior stays narrow around the wrong θ, so E\* underestimates the real regret and the selector accepts too much. T\* is hurt less because its aleatoric part still triggers rejections.
   - **Variant 1, empirical Bayes (needs several past deployments).** Fit β̂ = argmax_β Π_j p(D_j | β), where p(D_j | β) = ∫ Π_i (Σ_y w_{i,y} θ_y) Dir(θ | β) dθ and w_{i,y} = p_tr(y|x_i)/p_tr(y). Use Monte-Carlo EM (latent labels, conjugate Dirichlet) or a grid over the scale s with β = s·α. Protocol: fit β̂ on the adaptation sets of J earlier test priors drawn from p\*(θ), then evaluate on a new test prior. Never fit β̂ on the D being evaluated, since that uses the data twice. Report results as a function of J.
   - **Variant 2, hierarchical prior (works with one deployment).** Set β = s·α with α ~ Dir(1) and s ~ Gamma(a, b), and sample (θ, α, s) jointly in the MCMC. The marginal prior on θ is heavier-tailed. With small m the posterior stays wide, so E\* grows and the selector errs toward rejecting. With large m the data dominate.
   - **Reporting.** Add rows "prior + EB" and "prior + hierarchical" to Table 2, next to "correct" and "prior". Add the calibration plot from C3 (predicted E\* vs realized regret) for all four priors. The expected result is that the plain misspecified prior lies below the diagonal (overconfident) and the robust variants lie near it. The claim to support is that they recover most of the gap to the correct prior.
   - **Relation to the β trade-off.** A sparse test-prior Dirichlet improves calibration of the epistemic score but wrecks the Bayesian decision on CIFAR-100. A learned scale s lets the data choose the operating point instead of fixing it with `--beta`. Whether this resolves the CIFAR-100 case has to be tested.
   - **Scope.** This fixes only prior misspecification. The "uncalibrated posterior" rows come from a wrong p_tr(y|x) and need D2 instead.
   - **Code.** `code/distr_shift_exact/exact/priors.py` currently uses a finite prior set Θ with a uniform 1/C weight, not a Dirichlet. In that version, EB means learning the C mixture weights from past deployments (a short EM loop on top of `log_weights` in `exact/inference.py`), and the hierarchical variant means a Dirichlet hyperprior on those weights. Decide which version the paper uses before running the experiment.

## E. Presentation (7pq5, b9hk, AI review)

1. Introduce the shared template first: base predictor plus a selector that thresholds some uncertainty. Then add the AI review's table with one row per predictor (aleatoric, Bayesian, epistemic) and columns for available information, base action, uncertainty, selector and interpretation. This removes most of the repetition in Sections 3–4.
2. Use one symbol for the rejection cost throughout, or justify having two. Make T\* = A\* + E\* a displayed proposition instead of running text.
3. Explain what the oracle h(x,θ) is: a comparator that is never computed, only integrated over the posterior. Explain how δ is chosen: it is a tolerated regret in loss units, or it is set from a target coverage (see A3).
4. Wording: change "maximum performance degradation" to "posterior expected degradation". Tone down "certifies that no predictor can substantially improve" so it is explicitly conditional on the model.
5. Small fixes: Figure 1 bands should use √E\* and √v. The risk–coverage text says δ where it should say ε.
6. To make room, shorten the preliminaries and the Bayesian linear regression derivation.

---

## Priorities

If time is short, these three cover the reasons each reviewer gave for their score:
- **A1–A4:** honest positioning plus non-trivial theory, including the 0/1-loss result.
- **B1:** epistemic-score baselines.
- **C1 or C2:** one downstream experiment, acquisition or triage.

**C4** fixes W3 and also removes most of the oracle and posterior problems in D1–D2.

## Reviewer-to-action map

| Reviewer (score) | Main concern | Addressed by |
|---|---|---|
| 7RUA (4) | Novelty vs. LwR and excess risk; prior work (Senge, Hendrickx); label shift doesn't match motivation | A1–A3, C4 |
| 7pq5 (4) | Novelty; oracle not explained; choice of δ; no SoTA baselines; repetition | A3, B1–B2, E1–E3 |
| JmJM (3) | Only label shift; sensitivity to misspecification; scalability | C3–C5, D2, D6, D8 |
| b9hk (5) | Circular evaluation; relation to excess risk; structure; MRI-style experiment | A1–A2, C1–C2, E1–E2 |
| wdWz (5) | Theorem 1 trivial; contribution 2 not delivered; circular evaluation; missing epistemic baselines | A3–A4, B1, C1 |
| AI review | Posterior mismatch; plug-in oracle; coverage normalization; entropy claim; priority claims | D1–D3, A4, A1, E4–E5 |
