# AI_Review — AI_Reviewer

## title

AI Review

## review

**Title:** Epistemic Reject Option Prediction

**Synopsis of the paper**  
The paper proposes a reject-option predictor that abstains when limited training data prevent a well-informed prediction, rather than when the target is intrinsically ambiguous. It defines epistemic uncertainty as posterior expected regret relative to a predictor that knows the data-generating parameter. Synthetic regression and label-prior-shift experiments contrast this rule with rejection based on total predictive uncertainty.

**Summary of Review**  
The paper addresses a meaningful distinction between abstention due to reducible parameter uncertainty and abstention due to irreducible outcome uncertainty, using a loss-aware decision objective. The central pointwise minimization argument is coherent, but the experimental estimator conditions on a different parameter posterior from Equation (4) under the stated label-shift model. The real-data evaluation also uses a learned, changing plug-in comparator rather than the formal Bayes oracle, while the reported coverage metric is ambiguously normalized. An advertised entropy result is not developed in the main formulation, and the broad priority claim requires qualification in light of recent regret-based and epistemic selective-prediction work.

**Strengths**

- The paper isolates an operationally meaningful reason for abstention. The MRI example in Section 1 distinguishes collecting additional training cases from improving the current input, while Sections 3–4 encode that distinction through separate aleatoric, total, and epistemic objectives; this makes the abstention signal potentially actionable.

- The loss-relative formulation gives epistemic uncertainty a direct decision-theoretic interpretation. Equations (4)–(5) measure degradation against a parameter-informed Bayes action, and Theorem 1 derives the corresponding threshold selector, connecting uncertainty estimation to the cost of acting with finite information.

- The experimental design exposes the intended contrast rather than evaluating only aggregate accuracy. Figure 1 visualizes distinct rejection regions, and Figure 2 reports both risk–coverage and regret–coverage behavior; this illustrates how rejection based on total predictive risk differs from rejection based on finite-data regret.

**Weaknesses**

- The formal and implemented selectors condition on different parameter posteriors. Equation (4) integrates under $p(\theta,y\mid x,D)$, which entails $p(\theta\mid x,D)$ under the stated joint model, whereas the decomposition after Theorem 1 and the Section 5 estimators average $\theta\sim p(\theta\mid D)$. Under label shift, $p(x\mid\theta)=\sum_y p(x\mid y)p(y\mid\theta)$ depends on $\theta$, so the experiment does not estimate the theorem’s quantity unless the framework is explicitly reformulated as fixed-design or cut-posterior prediction.

- The real-data metric does not evaluate regret relative to a fixed true Bayes oracle. Section 5 constructs $\widehat h(x,\theta)$ from the learned label posterior in Equation (6), and the posterior-misspecification ablation changes this same posterior; consequently, the comparator changes between Table 2 settings. This makes lower values under misspecification—such as CIFAR-100 changing from $21.032$ to $14.704$ and OrganSMNIST from $2.626$ to $1.663$ for the epistemic method—unsuitable evidence of fixed-target performance degradation.

- The displayed coverage-curve estimator differs from the stated interpretation. Section 5 divides accepted regret and loss sums by the full evaluation-set size $K\cdot l$, whereas regret or risk “on accepted examples” ordinarily divides by the accepted count; as written, the ordinate is coverage multiplied by conditional selective regret or risk. This changes the area’s weighting, and the paper should state whether the equations or the AuReC/AuRC labels describe the actual implementation.

- The advertised entropy result is not established in the main formulation. Contribution 2 and Section 6 claim correspondence with entropy under cross-entropy loss, but the formal action space is $\mathcal Y$ rather than distributions over $\mathcal Y$, and only the squared-loss variance case is instantiated. Logarithmic loss requires probabilistic actions and produces an entropy difference or mutual-information quantity, so this central claimed contribution needs a precise statement in the main text.

- The broad priority claim does not sufficiently distinguish the contribution from recent work. Nagaraj et al. (2025) explicitly use data-induced regret to abstain from unreliable predictions, while Schweighofer et al. (2023) evaluate epistemic uncertainty for selective prediction; neither appears in the paper’s related work, references, or tables. These works do not duplicate the specific posterior expected-regret theorem, but they require narrowing the claimed first contribution to that precise decision-theoretic formulation.

**Suggestions for Improvement**

- A compact table before Section 4 could align each predictor’s available information, base action, uncertainty quantity, selector, and practical interpretation. This would reduce the burden of tracking $a^\*$, $A^\*$, $T^\*$, and $E^\*$ across Sections 3–4.

- The exact guarantee should be stated beside Theorem 1 and carried consistently into the MRI example: acceptance bounds posterior conditional expected regret under the assumed model and loss. This would avoid presenting the result as a model-independent certificate that no predictor using the input can improve substantially.

- A prospective data-acquisition evaluation could reveal additional examples targeted by rejected cases and then measure whether their epistemic scores and future rejection rates decrease. This would directly test the operational interpretation that epistemic rejection identifies where more training data are useful.

- Extending the empirical analysis to asymmetric or class-dependent losses would connect the loss-aware theory more directly to medical decisions in which false-negative and false-positive consequences differ.

**Additional Details and Minor Issues**

- Figure 1 plots $\mu(x)\pm v(x)$ and $\mu_m(x)\pm E^\*(x,D)$, although these quantities are variances or squared-loss risks; uncertainty bands in prediction units would use square roots.

- Table 1 contradicts the statement that epistemic rejection is “consistently better”: for BloodMNIST at $m=1$, Bayesian AuReC is $0.322$ versus $0.343$.

- For OrganAMNIST at $m=10$, Table 1’s scaled values differ by only $0.004$, or $4\times10^{-6}$ before scaling. Section 5 gives neither the MCMC sample count nor diagnostics needed to assess such small differences.

- The risk–coverage description varies the Bayesian selector using $\delta$, although that selector is defined using $\epsilon$.

- “Maximum performance degradation” should be replaced by “posterior conditional expected degradation”; Equation (4) is not a worst-case guarantee.

**References**

Nagaraj, S., Liu, Y., Calmon, F. P., & Ustun, B. (2025). Regretful decisions under label noise. *Proceedings of the 13th International Conference on Learning Representations*. ([proceedings.iclr.cc](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1377f76686d56439a2bd7a91859972f5-Abstract-Conference.html))

Schweighofer, K., Aichberger, L., Ielanskyi, M., Klambauer, G., & Hochreiter, S. (2023). Quantification of uncertainty with adversarial models. *Advances in Neural Information Processing Systems, 36*. ([proceedings.neurips.cc](https://proceedings.neurips.cc/paper_files/paper/2023/hash/3e0b96206965f5f05b0b4550c0e73ff0-Abstract-Conference.html))

# Official_Comment — Program_Chairs

## title

Phase 1 update

## comment

This paper remains in the AAAI-27 review process. Reviews for this paper will be provided at the conclusion of the Phase 2 reviewing period, before opening for Rebuttal.

# Official_Review — Program_Committee_7RUA

## title

Clear formulation, but limited novelty and insufficient evidence of practical benefit

## review

This paper studies learning with rejection based on epistemic uncertainty. The authors define the cost of an accepted prediction by its posterior expected regret, compared with a predictor that knows the true data-generating parameter. The optimal decision is then to use the Bayesian predictor and reject when this expected regret exceeds the rejection cost. The authors provide experiments on Bayesian linear regression and label-prior adaptation for image classification.

## strengths

1. The paper is generally clear and easy to follow.
2. The experiments include a synthetic example and eight real-world datasets, including several medical imaging datasets.

## weaknesses

1. I am not quite clear about what is new in this formulation. From my understanding, the method is an attempt to combine two existing ideas: **(A) the usual Learning with Rejection (LwR) framework**, where a prediction is rejected if its conditional risk is larger than the rejection cost, and **(B) measuring epistemic uncertainty by excess risk**, which has already been studied for abstention. However, for (A), I do not find a new learning objective, surrogate loss, or algorithm in this paper. Theorem 1 also seems rather direct, since A*(x,D) does not depend on ŷ, and the minimization over ŷ is just the original Bayesian prediction problem. As for (B), the advantages discussed by the authors, including the MRI example, seem to be properties of epistemic uncertainty itself. I do not see why we need the proposed formulation to obtain them. The experiments have a similar issue. Each selector performs better under its own metric, but this is largely expected from how the metrics and selectors are defined. I wonder what we actually gain compared with directly thresholding an existing epistemic uncertainty score.


2. I also have questions about the novelty claims. In Contribution 2, the authors claim a decision-theoretic justification for entropy- and variance-based epistemic measures. But these interpretations are not new, as uncertainty decomposition was studied by Depeweg et al. (2018), and the excess-risk view was discussed by Hofman et al. (2024) and Kotelevskii et al. (2025). Also, I am not sure about the claim that this is the first framework that rejects based on epistemic uncertainty. There are earlier works such as Senge et al. (2014), and the distinction between ambiguity and rejection has also been discussed in Hendrickx et al. (2024). It would be important to explain how the proposed formulation differs from these works, rather than only showing that epistemic uncertainty can be used for rejection.


3. For the experiments, all real-data results are based on label-prior shift. Here θ is a global class prior and D is unlabeled. This seems quite different from the motivation that epistemic uncertainty should be high in regions with insufficient training data. In fact, I do not see how the current experiments can examine this property, since the uncertainty comes from estimating a global prior. I would like to see experiments that are closer to the motivating setting.


Senge, Robin, et al. "Reliable classification: Learning classifiers that distinguish aleatoric and epistemic uncertainty." Information Sciences 255 (2014): 16-29.

## justification

My rating is mainly driven by the key weaknesses discussed above. Addressing these issues would make me more positive.

## feedback

Please see the weaknesses discussed above.

## rating

4

## confidence

2

# Official_Review — Program_Committee_7pq5

## title

Review

## review

The paper introduces an approach for developing reject-option predictors which leverages epistemic uncertainty only to produce accept–reject decisions. More specifically, the approach aims to minimise the expected regret, which is given by the delta between the learned predictor and a Bayes-optimal predictor with full knowledge. Using this knowledge, the approach abstains whenever the conditional regret for a given input exceeds a user-specified rejection cost. Empirical results demonstrate the effectiveness of the approach.

## strengths

* The paper investigates a timely and challenging problem that is well-aligned with the AAAI’ scope. Identifying when epistemic uncertainty is high, necessitating the acquisition of more data, is a highly important problem.

* Motivation: The paper describes very well the overall problem and the motivation underpinning the work. It is also appropriately positioned against existing work and related uncertainty quantification frameworks.

## weaknesses

* Preliminaries: The preliminaries, although they nicely describe the mathematical framework of the proposed approach, include several redundant terms in the effort to distinguish between the aleatoric reject predictor and its Bayesian-based counterpart. Essentially, the very similar text is repeated twice; it could be written more elegantly to reduce duplication and use the space for more important aspects (e.g., evaluation). 

* Novelty: Following from the previous point, the novelty of the work essentially lies in training the selector to either abstain or trigger the predictor model to provide its decision. Although this is interesting from an engineering perspective, the work's overall novelty is minimal and insufficiently substantiated. The authors should clearly explain the novel aspects of their work.

* Rigour: Given that the selector’s performance depends on the gap between the predictor and a Bayes-optimal predictor with full knowledge of the underlying parameter θ, the mechanism for establishing the latter (the Bayes-optimal predictor) is not sufficiently articulated. At the moment, (4) reports this as the ground truth prediction, which is somewhat of an oversimplification. The authors should provide additional details about this decision. 

* Rigour: A related concern is the rejection cost  δ, which is a key part of the overall learning framework. The selection of this coefficient is crucial for the overall performance of the proposed approach. The decision underpinning the selection of this coefficient is not 

* Evaluation: Although the evaluation considers different dimensions for the proposed approach, the evaluation lacks competitive baselines. Concretely, demonstrating the effectiveness of the approach mandates to evaluate it against SoTA regression models like BNNs, DNNs with dropout, CQR, MCCP, etc (making reasonable assumptions and customisations). Without such an evaluation, it is very difficult for readers to appreciate the usefulness and effectiveness of the approach. 

* Presentation: Although the paper is in general well-written and easy to follow, the presentation and writing style can be significantly improved. There is a lot of repetition in Sections 3 and 4, which reduces the readability of the manuscript and does not help readers to appreciate the contributions easily. Thus, the manuscript should be revised significantly to improve its readability.

## justification

Although the paper investigates an interesting problem, its limited technical novelty, insufficient mathematical rigour, and incomplete evaluation render it below the acceptance threshold for AAAI. From a methodological standpoint, the core innovation, i.e., training a selector to either abstain or trigger a predictor, is incremental, with crucial details left unclarified, including the mechanism for establishing the Bayes-optimal predictor and the selection of the key rejection cost coefficient δ. Also, the manuscript suffers from significant textual redundancy and the empirical evaluation lacks comparisons against state-of-the-art baselines, making it difficult to substantiate its practical utility and effectiveness.

## feedback

(1) How is the rejection threshold selected? 

(2) How does the approach compare against SoTA approaches? Why there is no evaluation against such baselines?

## rating

4

## confidence

4

# Official_Review — Program_Committee_JmJM

## title

Principled Formulation but Narrow Empirical Validation

## review

This paper introduces an epistemic reject-option predictor that abstains specifically when uncertainty is caused by insufficient training data, rather than by inherent aleatoric ambiguity. The formulation is based on minimizing conditional expected regret with respect to a Bayes-optimal predictor that knows the true data-generating distribution. The authors further show connections between this regret formulation and commonly used epistemic uncertainty measures. Experiments on synthetic regression and eight image-classification datasets under simulated label-prior shift compare the proposed method with a Bayesian reject-option predictor.

## strengths

The distinction between epistemic rejection and conventional rejection based on total predictive uncertainty is conceptually clear and potentially useful.
The expected-regret formulation provides a clean decision-theoretic interpretation of epistemic uncertainty.
The connection to entropy/variance-based epistemic uncertainty measures provides useful theoretical insight.
The experiments generally support the intended distinction: the proposed method performs better in terms of regret-coverage, while the Bayesian reject option performs better in conventional risk-coverage.

## weaknesses

Real-data evaluation is restricted to simulated label-prior shift, which is a rather specialized form of epistemic uncertainty.
The framework relies strongly on correct Bayesian model specification; Table 2 shows substantial degradation under prior/posterior misspecification.
The main empirical metric, expected regret, directly matches the proposed optimization objective, making comparison with broader reject-option methods less convincing.
Practical scalability of posterior inference is not sufficiently demonstrated.

## justification

The formulation is elegant and theoretically interesting, but the empirical evidence is relatively narrow and depends strongly on modeling assumptions. Broader experiments on realistic finite-data or distribution-shift settings would strengthen the contribution.

## feedback

How does the method perform beyond label-prior shift?
Can the authors clarify robustness to Bayesian model misspecification?
How scalable is the posterior-based uncertainty computation for larger models?

## rating

3

## confidence

5

# Official_Review — Program_Committee_b9hk

## title

Sound theory but seemingly self-confirming experiments

## review

The paper is about reject-option prediction, where a model may abstain instead of predicting. The standard rule abstains on total uncertainty, which lumps together ambiguous inputs and inputs the training data doesn't cover; the authors argue only the second should trigger abstention. They define regret as the gap to a fully informed model, prove that thresholding it is optimal, and note that ambiguity cancels out since a fully informed model would be just as stuck. They test against the standard rule on eight image benchmarks under label shift.

## strengths

- The distinction the paper draws is real, practically important, and well motivated. The tumour grading example communicates it in a paragraph.
- The decision-theoretic treatment is clean and the framework is general in the loss function.
- The synthetic linear regression figure displays the results nicely. The three accept-reject regions make the whole argument visible at a glance.
- Eight datasets across several medical imaging modalities, with various sampled deployment conditions and trials each, is a quite thorough experiment protocol.

## weaknesses

- Both methods use the same classifier and differ only in the score they rank by. Each is then evaluated on a measure built from the quantity it sorts by, so each wins its own metric by construction. That isn't wrong, but somehow uninformative, as it leaves nothing in the comparison bearing on whether the method is actually useful. 
- The authors state that they are the first to apply epistemic uncertainty to reject-option prediction. Yet, the whole approach seems very closely related to the notions known in the literature of excess-risk or reducible-error of epistemic uncertainty.
- the paper is hard to follow. The sentences here are fine. Almost every individual sentence is well-formed and says one thing. But the structure is hard to follow. For example: All three predictors share one shape, a base predictor plus a selector on some uncertainty, but that only gets said at the end of Section 3, so the derivations read as three separate arguments. The notation doesn't help: the rejection cost uses one symbol for two predictors and another for the third. The core result, that total uncertainty splits into aleatoric plus epistemic and the rules differ only in whether the aleatoric part is included, is buried in running text after Theorem 1. And the MRI motivation never matches with experiments that fix the network and vary only class proportions.
- The paper opens with a nice tumour grading example where an abstention should tell you whether to collect more scans or acquire a better one. It would be great to see an experiment that aligns with this idea, for example take the inputs each method declines, label them, retrain, and see which set helps more. If the paper is right, the epistemic set should win, because the other one is padded with inputs that are simply ambiguous.

## justification

The rating is driven by the first weakness: the evaluation is set up so that each method wins the metric built from its own score, so the experiments confirm the theory by construction but say nothing about practical usefulness. The clean framework and thorough protocol keep it at borderline.

## feedback

1. Is there any result in the paper whose outcome is not predetermined by which score each method ranks by? If so, which, and what does it show about practical usefulness?
2. How does the proposed framework differ, formally, from the excess-risk or reducible-error notions of epistemic uncertainty in prior work? What is new beyond applying that quantity to the reject decision?

## rating

5

## confidence

2

# Official_Review — Program_Committee_wdWz

## title

A principled formulation of epistemic rejection that lacks novelty and a convincing evaluation

## review

The paper proposes an epistemic reject-option predictor. It extends Bayesian decision theory from minimizing expected loss to minimizing expected regret, meaning the gap to the Bayes-optimal predictor that knows the true $\theta$. Theorem 1 shows the optimal rule pairs the standard Bayesian base predictor with a selector that rejects when the conditional expected regret exceeds a cost $\delta$. The idea is illustrated on Bayesian linear regression with closed-form quantities. It is evaluated on unsupervised label-prior-shift adaptation across 8 image datasets (3 natural, 5 MedMNIST), where $\theta$ is the target label prior with a Dirichlet prior and an MCMC posterior. The epistemic predictor wins on area under the regret-coverage curve, and the Bayesian predictor wins on area under the risk-coverage curve.

## strengths

- **Clear, well-motivated problem:** Separating “reject because data is insufficient” from “reject because the input is inherently ambiguous” matters in high-stakes settings. The MRI example makes the actionable difference concrete.
- **Principled formulation:** Casting epistemic rejection as a cost-based decision problem with an interpretable objective is elegant. The rejection cost $\delta$ is the maximum tolerated performance loss relative to an oracle.

## weaknesses

- **Limited theoretical novelty:** We know $A^* (x,D)$ does not depend on $\hat{y}$, so $E(x,D,\hat{y}) = T(x,D,\hat{y}) − A^* (x,D)$. The regret minimizer is therefore trivially $H^*$, and the selector follows from Chow-style pointwise reasoning. Theorem 1 is essentially a one-line consequence. The decomposition $T = A + E$ as excess risk is already known (Gruber & Buettner 2023; Kotelevskii et al. 2025; Hofman et al. 2024; Lahlou et al. 2023).
- **Contribution 2 is claimed but not delivered:** The correspondence between entropy/mutual information and regret under cross-entropy is never derived in the main text; only the squared-loss variance case appears, in the toy example. This result is also already known in the literature.
- **Circular evaluation:** The proposed selector is the optimal minimizer of AuReC’s underlying objective, so winning on AuReC (and losing on AuRC) mostly confirms Theorem 1. It does not demonstrate practical usefulness. Downstream benefit is never tested, e.g., better data acquisition, better triage, or better decisions in the MRI-type scenario.
- **Missing baselines:** The key question is whether the regret-based selector beats other epistemic measures such as mutual information, EPKL, probability variance, ensemble disagreement, or DEUP. Instead it is compared only against total uncertainty. Chow/plug-in and standard selective-classification baselines (e.g., max softmax, SAT, Deep Gamblers) are also absent.

## justification

The question is relevant, and framing epistemic rejection as regret minimization is clean and well presented. However, the theoretical core is nearly immediate from known excess-risk decompositions, and the advertised link to entropy/variance measures is not actually shown. The empirical evidence largely confirms that an optimizer of a metric wins on that metric. It lacks comparisons to existing epistemic uncertainty measures. The misspecification ablation reveals substantially worse robustness than the Bayesian baseline, which the text glosses over. Overall the contribution is below the bar in its current form.

## feedback

- Beyond the observation that $A^*$ is independent of $\hat{y}$, what is technically non-trivial in Theorem 1? How does your formulation differ from the excess-risk decompositions of Gruber & Buettner, Kotelevskii et al., and Lahlou et al.?
- Please provide the derivation for Contribution 2 (cross-entropy → mutual information, squared loss → variance) and clarify how it differs from known results.
- How does the regret-based selector compare on AuReC against other epistemic scores such as MI, EPKL, variance, or ensemble disagreement? This, not total uncertainty, is the relevant baseline.
- Can you demonstrate a practical benefit beyond AuReC, e.g., improved active acquisition or decision quality, given that AuReC is the objective your selector optimizes by construction?

## rating

5

## confidence

3

