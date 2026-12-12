# Dataset -- COMPAS Recidivism (ProPublica)

# 20260639 Caetana Rodrigues 

## Pipeline progress
| Week | Changes |
| --- | --- |
| 3 | changed the preprocessing doc - added a clean data set function to clean our data |
| 4 | changed the prepocessor function |
| 4 update | added the crossvalidation |
| 5 | added hyperparameter tuning |
| 6 | added two new models - oblique random forest and adaboost |
| 7 | added Gradient Boosting, HistGradientBoosting and Naive Bayes; 8 metrics from out-of-fold probabilities; ROC-AUC as the selection metric; scoreboard in `results/runs.csv` with the no-model floor and untuned score per run |
| 8 | added XGBoost (with gamma, reg_alpha, reg_lambda, min_child_weight in its search space); feature selection with VoteSelector as a Pipeline step, refit inside every fold, `min_votes` tuned with the model in nested CV; cached prep/select steps |
| 9 | used the pipeline in a different dataset, fixing errors coming from specific code for COMPAS |
| 10 | imputer as a setting (median, mean, knn, iterative, random_forest), numeric columns scaled before imputing; main.py saves the fitted pipeline to models/model.joblib; new predict.py predicts a CSV from the terminal |
| 11 | `AnomalyScore` step (Isolation Forest or LOF, fitted on each fold's training rows) appends how unusual each person is as a feature; `anomaly` section in config.yaml; anomaly method in the runs table and report header |
| 13 | `src/explain.py`: permutation importance (per fold), SHAP (bar, beeswarm, waterfall) and LIME for the final model, called from `main.py` when `explain.enabled`; `explain` section in config.yaml; plots saved to `results/explain_<run>/`; shap, lime, matplotlib in requirements.txt |

## Preprocessing decisions

## Best Model 

### Week 2 
--> logistic regression: 
Train accuracy: 0.680
Test accuracy:  0.678
Gap (train - test): +0.002

--> decision tree:
Train accuracy: 0.829
Test accuracy:  0.627
Gap (train - test): +0.202

--> Analysis: The best model is the logistic regression since the test accuracy is better than the decision tree. We can also see that the decision tree has a problem of overfitting, the train accuracy is much better than the test accuracy. 

### Week 3
--> logistic regression:
Train accuracy: 0.678
Test accuracy:  0.655
Gap (train - test): +0.023
    > The test accuracy dropped from 0.678 to 0.655. The gap between the training and test sets increased slightly from +0.002 to +0.023, indicating a minor loss in generalization.

--> decision tree:
Train accuracy: 0.799
Test accuracy:  0.603
Gap (train - test): +0.197
    > The test accuracy also declined, dropping from 0.627 to 0.603. Train accuracy fell from 0.829 to 0.799, reducing the gap from +0.202 to +0.197. Although the severe overfitting issue persists.

--> Analysis: The best model is the logistic regression, as its test accuracy (0.655) outperforms the decision tree (0.603). The decision tree continues to suffer from significant overfitting, demonstrated by a train accuracy (0.799) that remains much higher than its test accuracy (0.603).

### Week 4 (Without CV)
--> logistic regression: (max_iter = 2000 instead of 1000)
Train accuracy: 0.676
Test accuracy:  0.658
Gap (train - test): +0.018
    > with this week's encoder/scaler pair in place, 1000 iterations was cutting lbfgs off before it converged (a ConvergenceWarning, not a real problem,but worth just giving it enough room rather than living with the warning). The test accuracy improved slightly from 0.655 to 0.658. The gap between the training and test sets decreased from +0.023 to +0.018, indicating better generalization with the increased max_iter.

--> decision tree:
Train accuracy: 0.686
Test accuracy:  0.596
Gap (train - test): +0.090
    > The overfitting issue was significantly reduced, with the gap dropping from +0.197 to +0.090. However, this came at the cost of overall performance, as train accuracy fell from 0.799 to 0.686 and test accuracy decreased slightly from 0.603 to 0.596.

--> dummy:
Train accuracy: 0.549
Test accuracy:  0.550
Gap (train - test): -0.001

--> random_forest:
Train accuracy: 0.736
Test accuracy:  0.638
Gap (train - test): +0.097

--> Analysis: The best model is the logistic regression, as its test accuracy (0.658) is the highest among all models, outperforming the random forest (0.638), the decision tree (0.596), and the dummy baseline (0.550). It also shows excellent generalization, maintaining the smallest gap between train and test accuracy (+0.018).

### Week 5 (With CV now)
Did not run it before doing week 6

### Week 6
| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Logistic regression | 0.672 ± 0.013 (+0.003)  | — | — | — |
| Decision tree | 0.611 ± 0.015 (+0.084) | 0.675 ± 0.020 (+0.009) | 0.680 | 'model__max_depth': 9, 'model__min_samples_leaf': 101, 'model__criterion': 'gini' |
| Random forest | 0.652 ± 0.017 (+0.080) | 0.680 ± 0.015 (+0.009) | 0.682 | 'model__max_depth': 19, 'model__min_samples_leaf': 16, 'model__max_features': 'sqrt' |
| Oblique random forest | 0.650 ± 0.009 (+0.113) | 0.682 ± 0.014 (+0.011)  | 0.683 | 'model__estimator__tree__max_depth': 4, 'model__estimator__tree__min_samples_leaf': 2, 'model__estimator__project__n_components': 10 |
| AdaBoost | 0.676 ± 0.012 (+0.006) | 0.682 ± 0.016 (+0.005) | 0.684 | 'model__estimator__max_depth': 4, 'model__n_estimators': 220, 'model__learning_rate': 0.025081156860452335 |

--> Analysis: Th best model is the AdaBoost, because it has the highest tuned score (nested CV 0.682 ± 0.016, tied with the oblique random forest) and a very small train/validation gap (+0.005). However, its lead is not bigger than the fold-to-fold std: it is only 0.007 above the decision tree and 0.002 above the random forest, while the std is 0.014-0.020, so the four tuned models are statistically tied. The chosen hyperparameters match how each model works. The single decision tree needs big leaves (101) to stay smooth, and the random forest can afford deeper trees (19) because averaging reduces variance. The oblique forest ended up shallow (depth 4) because each split uses a random projection of up to 10 features and is already more expressive, and AdaBoost picked a low learning rate (0.025) with 220 trees, so each small step corrects the previous errors without overfitting. I would report 0.682 ± 0.016, the nested CV score, rather than the 0.684 best-trial score, because the latter is the maximum over 30 trials and therefore optimistic.

### Week 7
Selection metric: ROC-AUC · 5-fold stratified CV (same folds for every run) · tuned = nested CV, 30 Optuna trials

| Model | Untuned | Tuned (nested) ± std | Floor |
|---|---|---|---|
| Gradient boosting | 0.727 | 0.728 ± 0.014 | 0.500 |
| HistGradientBoosting | 0.717 | 0.728 ± 0.015 | 0.500 |
| Oblique random forest | 0.686 | 0.727 ± 0.015 | 0.500 |
| AdaBoost | 0.723 | 0.727 ± 0.014 | 0.500 |
| Random forest | 0.683 | 0.726 ± 0.013 | 0.500 |
| Logistic regression | 0.719 ± 0.014 | — | 0.500 |
| Decision tree | 0.605 | 0.718 ± 0.015 | 0.500 |
| Naive Bayes | 0.685 | 0.705 ± 0.012 | 0.500 |
| Dummy | 0.500 | — | 0.500 |

--> Selection metric: I chose ROC-AUC. COMPAS is a risk score used to rank defendants by how likely they are to reoffend, and ROC-AUC measures that ranking across all thresholds. Choosing the threshold, and so the trade-off between false positives and missed reoffenders, is a separate decision that shouldn't be made inside model selection. ROC-AUC is also less noisy than accuracy for comparing models, so the corrected t-test can actually separate them.

### Week 8
XGBoost, tuned (nested CV, 30 trials), ROC-AUC, same 5 folds. With selection, `select__min_votes` (1–3) was tuned together with the model.

| Run | Features (final model) | ROC-AUC (nested) |
|---|---|---|
| Without selection | 10 | 0.727 ± 0.016 |
| With selection | 2 | 0.725 ± 0.013 |

Corrected paired t-test (with − without): mean diff = −0.003, wins 1/5, p = 0.34

Features kept by the final model (min_votes = 3): `age`, `priors_count`

--> The model with selection scores 0.725, against 0.727 without it. The difference is smaller than the fold-to-fold std, and the corrected t-test finds no significant difference (p = 0.34), so the smaller model is as good. The final model keeps only `age` and `priors_count`, the two features every voter agreed on. That makes sense: they are the strongest predictors of reoffending in COMPAS, and the other features (juvenile counts, sex, charge degree, the missingness flags) add little once the model knows them. The chosen `min_votes` changed across the outer folds (2, 1, 2, 1, 2), and the top trials mix 1 and 3 at the same score, so how much to select barely matters here. I would keep selection on: a 2-feature model that ranks people as well as the 10-feature one is easier to explain and audit, which matters for a risk score used on real people. The cost is training time, since the selector fits three extra models per fold.

### Week 9
| What broke | Why it broke | How it was fixed |
| ---------- | ------------ | ---------------- |
| `KeyError: 'score_text'` in `fairness_report` | The fairness report always compared the model with COMPAS’s own risk score, a column only COMPAS has | Reference score moved to an optional config key `data.reference_score`; the comparison only runs when it’s set |
| No error: `"score_text"` hardcoded in `split_features_target` | Extras assumed COMPAS’s column | Extras built from `sensitive_attr` plus the configured reference column |
| No error: `?` was still a category (0 missing instead of 379 / 381 / 86) and the missingness flags were all zero | Placeholder cleanup only ran on columns listed in `canonical_categories`, which is empty for Adult | New `diagnostics.placeholder_columns`, handled by `_placeholders_to_nan` in `clean_dataset` |
| No predictions file | The pipeline never predicted label-free data | `predict_new_data` in `main.py` after the final refit, driven by `data.predict_path` and `output.predictions` |
| `compare_selection.py` only reads `results/runs.csv` | The week 8 comparison script assumed the COMPAS scoreboard | New `compare_runs.py`, which takes the scoreboard and two run ids as arguments |
| Fairness caption said "did NOT reoffend" | COMPAS wording in a general report | Neutral wording: "true class is 0, but were predicted 1" |

Check after cleaning (`python cleaning_check.py`): 6,000 rows; 379 missing in `workclass`, 381 in `occupation`, 86 in `native_country`; no `?` category left.

**Results**
Selection metric: ROC-AUC · 5-fold stratified CV on the 4,800 development rows (same folds for every run) · tuning off · F1 for class 1 at threshold 0.5

| Model | Feature selection | ROC-AUC | Accuracy | F1 | Reaches all three targets? |
|---|---|---|---|---|---|
| Dummy | off | 0.500 | 0.761 | 0.000 | no (floor) |
| Decision tree | off | 0.732 | 0.804 | 0.591 | no |
| Logistic regression | off | 0.894 | 0.846 | 0.638 | no |
| Random forest | off | 0.898 | 0.853 | 0.642 | no |
| HistGradientBoosting | off | 0.900 | 0.856 | 0.661 | no (ROC-AUC is 0.8997) |
| Gradient boosting | off | 0.908 | 0.860 | 0.667 | yes |
| **Gradient boosting (final)** | **min_votes 2** | **0.912 ± 0.016** | **0.862 ± 0.011** | **0.676 ± 0.036** | **yes** |
| *Target* | | *≥ 0.90* | *≥ 0.855* | *≥ 0.66* | |

Features kept by the final model (8 of 37): `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week`, `marital_status`, `occupation`, `relationship`. None of the `v` columns were kept.

Corrected paired t-test on ROC-AUC (final run − other run):

| Final run vs. | Mean diff | Wins | p |
|---|---|---|---|
| Logistic regression | +0.018 | 5/5 | 0.003 |
| HistGradientBoosting | +0.012 | 5/5 | 0.028 |
| Gradient boosting without selection | +0.004 | 3/5 | 0.33 |

Fairness (final model, out-of-fold): false positive rate 0.02 for women (n = 1,390) and 0.08 for men (n = 2,261).

Predictions for the 2,000 new people in `data/adult_new.csv`: `results_adult/predictions_adult_new.csv` (`id`, `probability`, `prediction`), 2,000 rows, 366 predicted to earn more than 50K.

--> Analysis: The hardest assumption to find was the placeholder cleanup. It never crashed, and the scores were already above the targets with `?` treated as a normal category, so only the check on the missing counts showed that the config was not doing what it said. What got the pipeline to the target scores was a boosting model on correctly cleaned data: logistic regression and the single tree stay below the accuracy and F1 targets, while gradient boosting reaches all three with default settings. Feature selection does not change the score significantly (p = 0.33), but it reaches the same score with 8 features instead of 37, so I keep it on. All 25 undocumented `v` columns were dropped, which suggests they are noise. Recall for class 1 is only 0.61 at threshold 0.5, so the model still misses about four in ten people who earn more than 50K.

### Week 10
XGBoost (config.yaml params), tuning off, feature selection off, ROC-AUC, same 5 folds. Scoreboard restarted (old runs in `results/runs_beforeW10.csv`), because adding `"nan"` to `placeholder_tokens` changed the cleaning.

| Imputer | Run | ROC-AUC (CV) |
|---|---|---|
| median | 20261118_141506 | 0.724 ± 0.017 |
| knn | 20261118_142002 | 0.725 ± 0.015 |
| iterative | 20261118_142113 | 0.724 ± 0.018 |
| random_forest | 20261118_142135 | 0.723 ± 0.016 |

Corrected paired t-test (`compare_runs.py`, median − other):

| Median vs. | Mean diff | Wins | p |
|---|---|---|---|
| knn | −0.001 | 2/5 | 0.658 |
| iterative | +0.000 | 3/5 | 0.933 |
| random_forest | +0.001 | 4/5 | 0.385 |

--> I keep median. The four imputers are within 0.002 ROC-AUC of each other, far less than the fold-to-fold std (~0.016), and no corrected test is significant. The model-based imputers have little to work with: they only see the five numeric columns, which say little about each other, so the simplest and fastest option is as good.

Predicting new data: `python predict.py data/compas_new_people.csv predictions.csv`

It loads the pipeline saved by `main.py` (`models/model.joblib`), so nothing is retrained, cleans the file with the same rules as training without dropping duplicates, and writes `predictions.csv` with one row per input row (20 here): `id`, `probability` (of reoffending within two years) and `prediction` (1 if the probability is ≥ 0.5). Gaps such as `"?"` are filled by the saved imputer, an unseen charge degree (`"X"`) is handled by the encoder, and the duplicated person gets the same prediction twice.

### Week 11
**My guess**

- Will the anomaly score improve the model? Yes
- Are the people who reoffend the outliers? Yes

Reoffending rate of the 5% most unusual people (by anomaly score) vs. everyone else, development set:

| Method | Top 5% (n = …) | Everyone else (n = …) |
|---|---|---|
| Isolation Forest | 0.58 (n = 290) | 0.44 (n = 5,481) |
| LOF | 0.52 (n = 289) | 0.45 (n = 5,482) |

XGBoost (config.yaml params), median imputer, tuning off, feature selection on, ROC-AUC, same 5 folds.

| Anomaly method | ROC-AUC (CV) |
|---|---|---|
| none | 0.721 ± 0.013 |
| isolation_forest | 0.714 ± 0.013 |
| lof | 0.715 ± 0.013 |

Corrected paired t-test (`compare_runs.py`, none − other):

| None vs. | Mean diff | Wins | p |
|---|---|---|---|
| isolation_forest | +0.007 | 4/5 | 0.270 |
| lof | +0.006 | 4/5 | 0.091 |

--> Was my guess right? No. The anomaly score did not help: both versions score slightly below the run without it (4/5 folds), and neither difference is significant. The reason shows in both tables: the Isolation Forest outliers do reoffend more (58% vs 44%), but they are unusual because of their priors and juvenile records, which the model already sees, so the score adds no new information; the selector drops it and the final model keeps only `age` and `priors_count`. I keep `method: "none"`: same or better score, one step less to fit and explain.

`predict.py` still works with the new step: `python predict.py data/compas_new_people.csv predictions.csv` writes 20 rows (the fitted detector is saved inside the pipeline).

### Week 13
Final model: XGBoost (config.yaml params), median imputer, no anomaly score, feature selection off (so the model sees all 10 features and SHAP can rank them), tuning off. ROC-AUC 0.724 ± 0.017.

**Global: the 3 most important features**

| Rank | Permutation importance (ROC-AUC drop) | Mean \|SHAP\| (probability) |
|---|---|---|
| 1 | priors_count (0.146 ± 0.016) | priors_count (0.140) |
| 2 | age (0.046 ± 0.008) | age (0.062) |
| 3 | age_cat (0.018 ± 0.013) | age_cat (0.055) |

--> Same order in both: `priors_count`, then `age`, then `age_cat`, and the other seven features are far behind (permutation importance ≤ 0.003, mean |SHAP| ≤ 0.015). The two methods measure different things, which shows in the size of the third feature: shuffling `age_cat` costs little ROC-AUC (0.018, with a std almost as large) because the model still has `age`, which carries the same information, while SHAP still gives `age_cat` almost as much credit as `age` (0.055 vs 0.062), because the two correlated features split the effect of being young or old. So `age_cat` is redundant for the score rather than unused, and "age" as a whole matters more than either column alone suggests.

**Local: two people**

*Person 9783 — probability 0.85 (23 years old, 6 priors, felony charge, male):*
- SHAP: starting from the average probability of 0.49, his 6 priors raise it by 0.19 and being under 25 raises it by another 0.15 (`age_cat` +0.10 and `age` +0.04 together); the felony charge (+0.02) and sex (+0.01) add very little. Result: 0.85.
- LIME (fidelity R² 0.68): "more than 4 priors" (+0.37), "age ≤ 25" (+0.14) and "under 25" (+0.13) push the probability up; "no juvenile felonies" (−0.09) pushes it down.

*Person 2656 — probability 0.17 (58 years old, 1 prior, felony charge, male):*
- SHAP: his age lowers the probability by 0.20 (`age` −0.15 and `age_cat` −0.05 together) and having only 1 prior lowers it by another 0.11; the rest is close to zero. From 0.49 to 0.17.
- LIME (fidelity R² 0.23): "0–2 priors" (−0.17), "age > 42" (−0.14), "no juvenile felonies" (−0.12) and "over 45" (−0.07) push the probability down; being male (+0.05) pushes it up a little.

--> Do they agree? On the main story, yes: for both people the same two things decide the prediction, priors and age, in the same direction (many priors and young → high; few priors and old → low). They disagree on `juv_fel_count`: LIME gives "no juvenile felonies" a clear negative weight (−0.09 and −0.12), SHAP gives it about 0. Both are right for their own question: SHAP compares with the average person, who also has no juvenile felonies, so having none changes nothing; LIME compares with fake people who don't satisfy the rule, i.e. people *with* juvenile felonies. LIME's weights are also larger than SHAP's (e.g. priors +0.37 vs +0.19) for the same reason: a different comparison.

Is LIME's fidelity high enough? For person 9783 (R² 0.68) its local linear model describes the pipeline reasonably well, so it is a useful second opinion. For person 2656 (R² 0.23) it does not: the linear model explains less than a quarter of the pipeline's behaviour around him, so I would not build an explanation on LIME there and rely on SHAP, which is exact for tree models (base value + contributions = the model's probability).

## The problem

In 2016, ProPublica investigated COMPAS, a risk-assessment algorithm
actually used by courts in Broward County, Florida, to help inform
bail and sentencing decisions. COMPAS scores a defendant's likelihood
of reoffending on a 1-10 scale; judges could see that score when
deciding, among other things, whether someone should be released
before trial. ProPublica obtained COMPAS's scores for thousands of
defendants and matched them against what actually happened over the
following two years, then published the data.

This dataset is that data: each row is one defendant, with their
demographics and criminal history at the time of screening, COMPAS's
own risk score for them, and whether they were actually rearrested
within two years.

**Your task:** predict `two_year_recid` -- will this person be
rearrested within two years? -- from the case facts. Once you have a
model, the more interesting question is the one ProPublica actually
asked: is it equally accurate for everyone, or does it get things
wrong more often, in a particular direction, for some groups than
others? `race` is deliberately excluded from the model's own inputs
(see `config.yaml` and `src/preprocessing.py`) so it can be used
afterward purely to check this, in `src/evaluate.py`.

Before any of that: look at the data first. It comes from a real
system with real data-entry and record-keeping quirks -- don't assume
every column is clean or consistent just because it loads without
error.

## Data dictionary

| column | type | description | notable values |
|--------|------|--------------|------------------|
| `id` | identifier | internal record id | not a model feature |
| `sex` | categorical | defendant's sex | `Male`, `Female` |
| `age` | numeric | defendant's age (years) at screening | |
| `age_cat` | categorical | age bucket | `Less than 25`, `25 - 45`, `Greater than 45` |
| `race` | categorical | defendant's race, as recorded | `African-American`, `Caucasian`, `Hispanic`, `Asian`, `Native American`, `Other`; excluded from model features, used only to audit fairness |
| `juv_fel_count` | numeric | number of prior juvenile felony offenses | |
| `juv_misd_count` | numeric | number of prior juvenile misdemeanor offenses | |
| `juv_other_count` | numeric | number of other prior juvenile offenses | |
| `juvenile_total` | numeric | total juvenile offenses | |
| `priors_count` | numeric | number of prior adult offenses | |
| `prior_offenses` | numeric | number of prior offenses | |
| `age_in_months` | numeric | age expressed in months | |
| `c_charge_degree` | categorical | degree of the current charge | `F` (felony), `M` (misdemeanor) |
| `decile_score` | numeric | COMPAS's own risk score | 1 (lowest risk) to 10 (highest risk); excluded from model features, used only for comparison |
| `score_text` | categorical | COMPAS's own risk category | `Low`, `Medium`, `High`; excluded from model features, used only for comparison |
| `two_year_recid` | binary | **target** -- was this person rearrested within two years? | `0` = no, `1` = yes |

Source: derived from [propublica/compas-analysis](https://github.com/propublica/compas-analysis) (the data behind the "Machine Bias" investigation). Personally-identifying columns (name, date of birth, case numbers, charge descriptions) were removed.
