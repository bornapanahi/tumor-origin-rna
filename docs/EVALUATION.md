# Evaluation protocol

> Research and education only. Not medical advice and not a diagnostic tool.

This document describes how models are trained and evaluated. All numbers live in
[`reports/results/summary.md`](../reports/results/summary.md) (written by
`tumor-origin evaluate`) and [`reports/results/robustness.md`](../reports/results/robustness.md)
(written by `tumor-origin robustness`); neither is ever edited by hand.

## Pre-specified choices

Fixed before any result was seen, so they cannot be tuned to the results:

* **Primary model:** L2-regularised multinomial logistic regression
  (`tumor_origin.models.PRIMARY_MODEL`). It is the simplest, most interpretable model,
  and it is the one used for explanations. The other four models are comparisons.
* **Primary measures:** multiclass log loss and Brier score (proper scoring rules that
  reward calibrated probabilities), then one-vs-rest (OvR) AUROC. Accuracy is reported
  only as a description, because it is near ceiling on this dataset.
* **Seed:** `seed = 42` in `configs/default.toml`. All fold splits, model seeds and
  bootstrap draws derive from it (`tumor_origin.seed.derive_seeds`).

## Nested cross-validation (no leakage)

```
outer: StratifiedKFold(5, shuffle, seeded)   -> estimates performance
  inner: StratifiedKFold(3, shuffle, seeded) -> GridSearchCV, scored by log loss
    pipeline: VarianceThreshold -> SelectKBest(ANOVA F, k) -> StandardScaler -> model
```

* The variance filter, gene selection (`k` in {10, 25, 50, 100, 500, 2000} is tuned) and
  scaling are
  pipeline steps. They are refitted on every inner and outer training split and never see
  held-out samples. `tests/test_leakage.py` checks this directly: a spy step records the
  rows used in every fit and the test asserts no fit ever includes the current outer test
  fold.
* Each sample gets one out-of-fold (OOF) probability vector from a model that did not see
  it. All pooled metrics are computed on these OOF predictions.
* **Permutation null:** the primary model's full nested pipeline is rerun on 50
  independently permuted label vectors (`tumor-origin robustness`). The spread of macro
  AUROC across those runs is the null distribution; one permutation would not be a null,
  and could not reveal a small leak. A positive control in the tests shows that selecting
  genes on all samples first does inflate AUROC on pure noise, so the leakage test is able
  to fail. Note what permutation cannot test: each tumor type comes from its own TCGA
  project, so project-level technical differences travel with the label itself.

### Grid change since version 0.1.0

Version 0.1.0 tuned `k` over {100, 500, 2000}. The random forest chose `k = 100`, the
lower edge of that grid, in all five outer folds, which means the best value may have
been below the grid. The grid now extends down to 10 for every model, and all results
were regenerated.

## Models

| Name | Model | Tuned |
|---|---|---|
| `logreg` (primary) | multinomial logistic regression, L2 | `alpha` (= 1/C), `k` |
| `svm` | RBF SVM + Platt (sigmoid) scaling fitted by internal 5-fold CV | `C`, `k` |
| `random_forest` | 500 trees | `min_samples_leaf`, `k` |
| `gradient_boosting` | histogram gradient boosting, 200 iterations | `max_depth`, `k` |
| `mlp` | one hidden layer (64 units), Adam | L2 `alpha`, `k` |
| `logreg_unweighted` | ablation: `logreg` without class weights | `alpha`, `k` |

### Note on the logistic regression grid

The inner loop picked the weakest penalty in the grid (`alpha = 0.001`) in 4 of 5 outer
folds in version 0.1.0 and in 5 of 5 after the `k` grid was extended. An earlier run whose grid stopped at `alpha = 0.01` also picked its weakest value,
and produced the same pooled metrics to four decimals. Because the classes are close to
linearly separable, the amount of L2 penalty barely matters in this range. The grid was
not widened further.

## Class imbalance

COAD has 78 of 801 samples (9.7%) versus BRCA 300 (37.5%). Handling:

1. Stratified outer and inner folds, so every fold keeps the class mix.
2. Inverse-frequency class weights (`class_weight="balanced"`) for every model; the MLP
   gets the equivalent per-sample weights (`BalancedMLPClassifier`).
3. Reporting balanced accuracy, macro F1 and per-class recall, not only accuracy.
4. The `logreg_unweighted` ablation shows what the weighting changes.

Note that class weights change the implied class priors, which can shift calibration.
This is checked in the calibration table rather than assumed away.

## Measures

The set follows the recommendation of Van Calster et al. (STRATOS TG6; arXiv
[2412.10288](https://arxiv.org/abs/2412.10288), published in *Lancet Digit Health* 2025,
doi:10.1016/j.landig.2025.100916): AUROC, a calibration plot, net benefit with decision
curve analysis, and probability distributions per outcome category. That paper covers
binary outcomes, so here each class is treated one-vs-rest, and multiclass proper scores
are added.

* **Discrimination:** OvR AUROC per class and macro-averaged.
* **Overall:** multiclass log loss and Brier score (sum over classes, range 0 to 2).
* **Uncertainty, three ways:** (1) 95% percentile bootstrap intervals (1,000 resamples of
  the pooled OOF predictions), which ignore model-refit variability and are optimistic;
  (2) the standard deviation across the 5 outer folds; (3) the spread across 10 complete
  nested-CV repeats with different seeds (`tumor-origin robustness`), which captures
  split and refit variability. Model rankings are judged against (3).
* **Calibration:** OvR reliability diagrams (10 equal-width bins); calibration intercept
  (calibration-in-the-large, slope fixed at 1), calibration slope, and expected
  calibration error per class with equal-width and with equal-mass (adaptive) bins. With
  predictions piled at 0 and 1, equal-width ECE is dominated by the two end bins and is
  small by construction, so it says little here. When predictions separate a class
  perfectly, the slope is not identifiable; the table flags this. The limit on these
  curves is separation, which more samples would not fix. Multiclass calibration plots in the sense of
  Van Hoorde et al. (*J Biomed Inform* 2015;54:283-293) are a possible extension.
* **Risk-coverage (abstention):** samples are ranked by their largest class probability
  and the model abstains on the least confident first; the curve shows the error rate
  among the kept samples against the share kept. With no clinical threshold, abstaining is
  the decision a closed-set classifier can actually make, and the curve uses the
  probabilities directly. Summaries: area under the curve (AURC) and the largest coverage
  with zero errors.
* **Decision curves (appendix, primary model only):** net benefit = TP/n - FP/n x t/(1-t)
  for the rule "call class k if P(k) >= t" (Vickers & Elkin, *Med Decis Making* 2006,
  doi:10.1177/0272989X06295361). There is no clinical threshold for this research task, so
  they are illustrative only.
* **Probability distributions:** for each class, the OOF P(class) for samples that are
  and are not that class, on a log-odds axis.

## Explanations

For the primary model, per outer fold and on that fold's held-out samples only:

* **SHAP** (`shap.LinearExplainer`, all training samples as background): mean |SHAP| per
  gene and class.
* **Permutation importance:** increase in log loss when one gene is shuffled (10
  repeats).
* **Stability:** mean pairwise Jaccard overlap of the top-10/20/50 genes across folds; a
  correlation-aware overlap that also counts a gene as recovered when the other fold's
  top-k holds a gene correlated with it at |r| >= 0.8 (Jaccard scores two folds that pick
  different members of one co-expressed module as disagreeing); the Spearman correlation
  of whole importance rankings; the per-fold rank of the overall top genes; how often each
  gene survived selection; and the overlap between the SHAP and permutation rankings.
  For an L2 linear model SHAP is close to a rescaling of the coefficients, so SHAP mostly
  restates what the model weights say.
* **Direction:** whether a top gene's mean expression is higher or lower in its class
  than in the others (descriptive only).

### Gene names are anonymised

The UCI extract labels genes `gene_0` ... `gene_20530`. Public repositories disagree on
whether these can be mapped back to gene symbols, and none of those claims was verified
for this project. Mapping requires the original Synapse file (`syn4301332`), which is not
reachable from the build environment. **A biological sanity check of the top genes is
therefore not possible on this extract**, and none is claimed. The signatures are
reported as column ids so the check can be done if the mapping becomes available. A second
attempt (December 2026) to reach Synapse, the GDC API, UCSC Xena and UCI was again refused
by the build environment's network policy. Recovering the symbols and checking the top
genes against known lineage markers for each class is the first next step.

## Robustness studies (`tumor-origin robustness`)

* **Seed repeats:** nested CV for all six models with seeds 1 to 10 (new outer and inner
  folds, new model seeds). Reported: mean, SD, range of log loss per model, how often each
  model ranks first, pairwise wins, and every misclassified sample with how many runs,
  models and seeds made the same error.
* **Permutation null:** see above (50 permutations, primary model).
* **Closed-set test:** for each tumor type in turn, that type is removed, nested CV is run
  on the other four, and the removed samples are scored by the outer-fold models (each
  sample by exactly one). This is a selectivity test: it shows what probabilities a type
  the model has never seen receives. Reported per held-out type and model: median largest
  probability, share assigned with probability at least 0.9 and 0.99, the class they are
  mostly assigned to, and the AUROC of (1 - largest probability) for telling unseen from
  known samples.

Every unit of work is cached under `outputs/robustness/`, so an interrupted run resumes.

## Known limitations

* All five tumor types come from TCGA; there is no external validation cohort.
* Each tumor type comes from a single TCGA project, so project-level technical
  differences (submitting sites, processing batches) cannot be separated from biology
  with this data; part of the signal may be technical.
* The five classes are separable from expression with near-ceiling accuracy, so small
  differences between models are within noise. This is not a novel result; the value of
  this project is the rigour of the evaluation, not the accuracy number.
