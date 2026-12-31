# Analysis protocol, version 1.0

Fixed 2026-12-30 13:04 UTC, before any prediction model was trained. Not registered in a public registry.

**What was already known when this was written:** participant counts, case counts, missing values and period-to-period shifts in the variables (Notebook 1). No model performance was known.

## 1. Question

Can the evidence available at a model-release date identify the model that gives the most net benefit in the next period, and what does each release rule cost in changed recommendations?

## 2. Data

NHANES, 11 periods (1999-2000 to 2017-2018, and August 2021-August 2023). Different people in each period: repeated cross-sectional data. The 2017-March 2020 files are not used because they repeat participants.

## 3. Two decision tasks (reported with equal standing)

| | Task A | Task B |
|---|---|---|
| Decision | Add an HbA1c test to a routine sample? | Add a urine albumin test to a routine sample? |
| Eligible | Examined, age 20+, not known pregnant, HbA1c measured, not told of diabetes (borderline answers kept), not on insulin | Examined, age 20+, not known pregnant, urine albumin and creatinine measured, not told of weak or failing kidneys, no dialysis |
| Case | HbA1c >= 6.5% | Albumin-to-creatinine ratio >= 30 mg/g, as published |
| Risk threshold | 5% (19 unneeded tests accepted per case found) | 15% (about 5.7 unneeded tests per case found) |
| Threshold range | 3% to 10% | 10% to 25% |
| Releases in the primary analysis | 8 | 7; the 2021-2023 period is reported separately (new albumin method) |

Everyone needs at least 18 of the 36 laboratory values.

## 4. Predictors (37)

Age (capped at 80), sex, 15 blood-count values, 20 routine chemistry values. LDH is dropped (29-33% missing in 2021-2023). Serum creatinine for 1999-2000 and 2005-2006 is corrected with the equations CDC highly recommends. No other conversion is applied: other laboratory changes stay in as real shifts. HbA1c, urine values, diagnoses, body measures and fasting time are never predictors.

## 5. Candidate models (12)

Six algorithms: ridge logistic regression; ridge logistic regression with splines; random forest; XGBoost; LightGBM; CatBoost. Each with and without logistic recalibration (intercept and slope) fitted on out-of-fold predictions.

Hyperparameters: 6 settings per algorithm, chosen by log loss in 3-fold cross-validation inside the training periods, with survey clusters kept whole. Tuning is repeated for every training window. Missing values: median from the training data for logistic models and random forest; handled internally by the boosting methods.

M[c, j] is candidate c trained on periods 1 to j, for j = 2 to 10.

## 6. Release dates and what is known on each

At release k (k = 3 to 10), periods 1 to k are known.

- **Release-day evidence:** M[c, k-1] scored on period k, which it has not seen.
- **What goes live:** the chosen candidate refitted on all known data, M[c, k].
- **Outcome:** the live model scored once on period k+1. Nothing from period k+1 is used earlier.

## 7. Release policies

1. **Static.** The candidate with the highest AUROC at the first release, never changed.
2. **Recalibrate.** The same model; intercept and slope refitted on period k at each release.
3. **Retrain.** The same candidate, refitted on all data at each release.
4. **Highest AUROC.** Choose again at each release.
5. **Lowest Brier score.** Choose again at each release.
6. **Highest net benefit** at the task threshold. Choose again at each release.
7. **Average.** Mean prediction of all 12 refitted candidates.
8. **Release gate.** Keep the live model unless a challenger passes every check on period k. The challenger is the candidate with the lowest Brier score.
   - Evidence: probability of at least 0.80 that the challenger has more net benefit than the live model (difference divided by its survey-design standard error, normal approximation).
   - Calibration: observed/expected ratio and calibration slope of the challenger both within 0.80 to 1.25.
   - Change budget: at most 100 changed recommendations per 1,000 people, unless the probability is at least 0.975.
   - Subgroups: no group (men, women, 20-44, 45-64, 65+) in which net benefit is significantly lower (z below -1.96).
   - If a check fails: recalibrate the live model on period k when its observed/expected ratio or slope is outside 0.80 to 1.25; otherwise change nothing.
   - At the first release the gate starts with the lowest Brier score.

References, not policies: test nobody, test everybody, a simple rule (Task A: age 35-70 and BMI >= 25; Task B: known diabetes), the average candidate (random choice) and the best candidate in hindsight.

## 8. Outcomes

- **Realized net benefit** per 1,000 people in the next period, averaged over releases with equal weight.
- **Changed recommendations** per 1,000 people: the newly released model against the model it replaces, both applied to the next period. Averaged over releases 2 onward.
- Rank agreement: Spearman correlation across the 12 candidates between a release-day metric and next-period net benefit.
- Descriptive: AUROC, AUPRC, Brier score, sensitivity, specificity, observed/expected ratio, calibration slope, by policy, release and subgroup.

## 9. Confirmatory hypotheses (per task)

- H1a / H1b: choosing by net benefit / by Brier score gives more realized net benefit than choosing by AUROC.
- H2a / H2b: release-day net benefit / Brier score has a higher rank agreement with next-period net benefit than AUROC has.
- H3: the gate changes fewer recommendations than Retrain, and its net benefit is not lower by more than 1 per 1,000 people (both parts needed).

Ten one-sided tests, Holm correction, family-wise 5%. Everything else is exploratory.

## 10. Uncertainty

Rescaled survey bootstrap (Rao-Wu): 2,000 replicates resampling clusters within strata, independently in each period. Each period keeps the same weights in its two roles (evidence, then outcome). In every replicate the release-day metrics, the choices and the outcomes are recomputed, so uncertainty in the choice is included. Fitted models are held fixed. Intervals are percentile intervals. There are only 7 or 8 releases, so results are also shown release by release.

## 11. Sensitivity analyses

Tuned settings are reused, models are refitted.

1. Three most recent periods only for training.
2. Alternative outcome: HbA1c >= 5.7% (threshold 30%); albumin ratio after CDC conversions.
3. Complete cases only.
4. Without glucose (Task A).
5. Raw serum creatinine.
Without refitting: threshold range; survey-weighted scoring; gate evidence level 0.50 and 0.95; change budget 50 and 200; Task B with 2021-2023 included.

## 12. Reporting rules

All policies, releases and hypotheses are reported whatever the result. Changes to this protocol are logged with a reason in PROTOCOL_CHANGES.md.
