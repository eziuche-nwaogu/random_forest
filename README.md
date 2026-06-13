# Random Forest Classification – Airline Customer Satisfaction Analysis

## Project Overview
This project analyzes airline passenger survey data to build an optimized **Random
Forest** classifier predicting passenger `satisfaction` (satisfied / dissatisfied), and
compares it against a single **Decision Tree** baseline. The focus is on a rigorous
three-way data split (train/validation/test), leakage-free hyperparameter tuning with
`GridSearchCV` + `PredefinedSplit`, and translating model results into business
recommendations.

## Dataset
- **Source file:** `Invistico_Airline.csv`
- **Rows:** 129,880 (129,487 after dropping 393 rows with missing
  `Arrival Delay in Minutes`)
- **Columns:** 22 — a binary target (`satisfaction`), demographic/trip fields
  (`Customer Type`, `Age`, `Type of Travel`, `Class`, `Flight Distance`), 14 service
  ratings on a 0–5 scale (e.g. `Seat comfort`, `Inflight wifi service`,
  `Online boarding`), and two delay fields.
- **Class balance:** ~54.7% satisfied / ~45.3% dissatisfied.
- **Preprocessing:** dropped rows with missing values; one-hot encoded
  `Customer Type`, `Type of Travel`, and `Class` (drop-first).

## Split Strategy
A **60/20/20 train/validation/test** split (stratified on `satisfaction`) was used:

- **Training (60%, 77,691 rows):** used to fit candidate models.
- **Validation (20%, 25,898 rows):** used exclusively to score hyperparameter
  candidates via `PredefinedSplit`, never used to fit any candidate model.
- **Test (20%, 25,898 rows):** held out entirely until final evaluation — never seen
  during tuning or fitting.

`PredefinedSplit` was constructed by concatenating train + validation rows and assigning
fold labels (`-1` = training fold, `0` = validation fold), so `GridSearchCV` fits each
candidate on the training rows and scores it only on the validation rows — eliminating
test-set leakage during model selection.

## Hyperparameter Tuning Approach
`GridSearchCV` (scoring = `f1`, `cv` = the `PredefinedSplit` above) searched over:

| Hyperparameter | Values searched |
|---|---|
| `n_estimators` | 50, 100, 200 |
| `max_depth` | 10, 20, 30, None |
| `min_samples_leaf` | 1, 2, 5 |

**Best parameters found:** `n_estimators=100`, `max_depth=30`, `min_samples_leaf=1`
**Best validation F1-score:** 0.956

The final Random Forest was refit on the combined train+validation data using these
parameters, then evaluated once on the held-out test set.

## Results: Decision Tree vs. Random Forest (Test Set)

| Metric | Decision Tree | Random Forest |
|---|---|---|
| Accuracy | 0.9178 | **0.9535** |
| Precision | 0.9125 | **0.9661** |
| Recall | 0.9399 | **0.9483** |
| F1-score | 0.9260 | **0.9571** |
| Train Accuracy | 0.9269 | 0.9999 |
| Test Accuracy | 0.9178 | 0.9535 |
| Train − Test Gap | 0.0091 | 0.0464 |

The Random Forest improves every test-set metric over the Decision Tree (F1-score
0.926 → 0.957). While the Random Forest's train+val accuracy is nearly perfect (it fits
training data very closely with `max_depth=30`), its **test-set performance is
substantially higher** than the Decision Tree's — the ensemble's variance reduction
converts that extra training fit into genuinely better generalization rather than pure
memorization. Comparing test-set metrics is the relevant measure for deployment
purposes.

## Top Feature Importances (Random Forest)

| Rank | Feature | Importance |
|---|---|---|
| 1 | Inflight entertainment | 0.224 |
| 2 | Seat comfort | 0.140 |
| 3 | Ease of Online booking | 0.075 |
| 4 | Online support | 0.062 |
| 5 | Leg room service | 0.045 |
| 6 | Food and drink | 0.044 |
| 7 | On-board service | 0.041 |
| 8 | Flight Distance | 0.040 |
| 9 | Customer Type (disloyal) | 0.035 |
| 10 | Age | 0.032 |

## Business Recommendations
1. **Cabin experience first:** Inflight entertainment and seat comfort are by far the
   strongest satisfaction drivers (>36% combined importance) — prioritize cabin and
   entertainment system upgrades, especially in Economy.
2. **Digital touchpoints next:** Online booking ease and online support rank in the top
   5 — improving the booking platform and digital support is a high-leverage,
   relatively low-cost investment.
3. **Benefits are broad-based:** Demographic/loyalty features rank lower than service
   features, so service-quality improvements should benefit the entire passenger base.
4. **Deploy the Random Forest:** It delivers a meaningfully higher F1-score (0.957 vs.
   0.926) than the Decision Tree at modest added compute cost — recommended as the
   production satisfaction classifier.

## Repository Contents
```
notebook/random_forest_airline.ipynb   # Full analysis, executed end-to-end
data/Invistico_Airline.csv             # Dataset
outputs/                                # Saved charts (confusion matrix, comparison, feature importance)
README.md                               # This file
```

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook notebook/random_forest_airline.ipynb
```
