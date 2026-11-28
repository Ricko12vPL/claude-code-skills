---
name: machine-learning
description: Use when building, training, evaluating, debugging or deploying a machine learning model - tabular models with scikit-learn, XGBoost, LightGBM or CatBoost, deep learning with PyTorch, feature engineering, train/validation/test splitting, cross-validation, choosing metrics, class imbalance, hyperparameter tuning, overfitting, data leakage, probability calibration, model serving, drift monitoring. Triggers - "train a model to predict", "which model should I use", "validation score is great but production is bad", "is this data leakage", "loss is not decreasing", "tune hyperparameters", "imbalanced classes", "deploy this model", "the model got worse over time".
---

# Machine Learning

Most machine learning failures are evaluation failures. The model trains, the
number looks good, and the number was measuring the wrong thing: information
leaked across the split, the metric did not match the decision, or the test set
was used to choose the model. So the evaluation is designed before the model.

**Fix the split, the metric and a baseline before any modelling. Fit every
data-dependent step inside the training fold. Touch the test set once.**

## Workflow

1. **State the decision.** What action follows a prediction, and what does each
   kind of error cost? That fixes the metric and the operating threshold.
2. **Split first**, before looking at distributions or engineering features. The
   split must mimic how the model will meet new data (table below).
3. **Build a baseline**: predict the mean or majority class, then a linear model
   or a default gradient-boosted model. Anything more complex has to beat it.
4. **Put preprocessing in a pipeline** so scalers, imputers, encoders and feature
   selection are fitted on training folds only.
5. **Iterate on validation data**: features first, then model family, then
   hyperparameters. Read the errors, not only the score.
6. **Evaluate once on the test set**, with a confidence interval.
7. **Ship with monitoring**: input drift, prediction drift, and the real outcome
   when it arrives.

## Choosing the split

| Data | Split | Why |
|---|---|---|
| Independent rows | stratified K-fold | keeps class balance in every fold |
| Several rows per user, patient, device or document | group K-fold by that entity | the same entity on both sides lets the model memorise it |
| Time-ordered, or predicting the future | time-based: train on the past, test on what follows, with a gap as long as the label horizon | a random split trains on the future |
| Both grouped and time-ordered | split by time, then check no group straddles the boundary | either leak alone is enough to fool you |
| Very small data | repeated or nested cross-validation | one split is mostly noise |

If a random split and a time or group split give very different scores, the lower
one is the truth.

## Choosing the metric

| Task | Use | Avoid |
|---|---|---|
| Balanced classification | accuracy plus log loss | accuracy alone |
| Rare positive class | PR-AUC, recall at a fixed precision | accuracy, and ROC-AUC alone (it looks fine at 1% prevalence) |
| Probabilities drive the decision | log loss or Brier score, with a calibration plot | metrics that only rank |
| Ranking or retrieval | NDCG, MAP, recall@k | accuracy |
| Regression | MAE when all errors cost alike, RMSE when large ones cost more | R-squared alone; MAPE when targets are near zero |
| Forecasting | error against a naive forecast (MASE), by horizon | a single number pooled over horizons |

Report the metric with an interval (bootstrap the test set, or use the spread
across folds). A difference smaller than the interval is not an improvement.

## Choosing the model

| Data | Start with | Then |
|---|---|---|
| Tabular, any size | gradient-boosted trees (LightGBM, XGBoost, CatBoost) | linear or logistic regression as the interpretable reference |
| Tabular, small and noisy | regularised linear model | boosted trees with strong regularisation |
| Text | a pretrained transformer, fine-tuned or used for embeddings | TF-IDF plus a linear model as the baseline to beat |
| Images, audio | a pretrained network, fine-tuned | train from scratch only with very large data |
| Time series | seasonal-naive, then boosted trees on lag features | sequence models, when there are many related series |

On tabular data, deep networks rarely beat well-tuned boosted trees. Reach for
them when the input is raw signal, text or images.

## Leakage checklist

- [ ] Split made before any statistic was computed on the data
- [ ] Scaling, imputation, encoding, feature selection and resampling happen
      inside the pipeline, fitted on training folds only
- [ ] No feature is recorded after the moment of prediction, or derived from the label
- [ ] Target encoding is computed out of fold
- [ ] Duplicates and near-duplicates do not straddle the split
- [ ] Entities and time periods do not straddle the split
- [ ] Hyperparameters and thresholds were chosen on validation data, never on test
- [ ] One feature with implausibly high importance has been explained

A score that looks too good is the main symptom. Investigate before celebrating.

## Class imbalance

Keep the natural class ratio in validation and test data. Then, in order: choose
a metric that reflects the rare class, set class weights, and tune the decision
threshold on validation data. Resampling such as SMOTE goes inside the pipeline
so it touches training folds only, and it distorts predicted probabilities, so
recalibrate afterwards. Often class weights plus a tuned threshold is enough.

## Tuning

Tune after the features and the split are settled; a better feature is usually
worth more than any hyperparameter. Use random search or Optuna (TPE) rather
than a grid, with early stopping for boosted trees and networks. For boosted
trees the parameters that matter are learning rate with number of trees, tree
size (`num_leaves` or `max_depth`), minimum samples per leaf, and row and column
subsampling. Every configuration tried is a look at the validation set; with
many trials, confirm the winner on fresh folds.

## Deep learning habits

1. Overfit a single batch first. If the loss does not reach near zero, the bug is
   in the model, the loss or the data pipeline, and more training will not fix it.
2. Start from a known-good recipe: AdamW, learning-rate warmup then cosine decay,
   gradient clipping, mixed precision on GPU.
3. Change one thing at a time and log every run with its config and seed.
4. Watch training and validation curves together; checkpoint on the best
   validation metric and stop early.
5. `model.train()` and `model.eval()` matter: dropout and batch norm behave
   differently, and forgetting `eval()` silently degrades validation scores.

## Reading symptoms

| Symptom | Likely cause | Try |
|---|---|---|
| Train good, validation poor | overfitting | more data, regularisation, simpler model, early stopping |
| Both poor | underfitting, weak features or a bug | check the pipeline end to end, add features, increase capacity |
| Validation good, production poor | leakage, or production data differs from training data | audit the split; compare feature distributions train versus live |
| Loss is NaN | learning rate too high, bad input values, log of zero | lower the rate, check inputs, clip gradients, add epsilon |
| Loss flat from the start | learning rate too low or too high, labels misaligned, frozen parameters | overfit one batch; verify inputs and labels pair up |
| Validation better than training | dropout or augmentation active only in training, or leakage in the validation set | usually benign; rule out leakage |
| Good metric, bad decisions | metric does not match the cost of errors | return to step 1 |
| Slow decay after deployment | drift in inputs or in the input-outcome relationship | monitor, retrain on a schedule or on a trigger |

## References

| File | When |
|---|---|
| `references/tabular-recipes.md` | leak-free scikit-learn pipeline, group and time splits, LightGBM with early stopping, Optuna, calibration and threshold choice, bootstrap intervals |
| `references/pytorch-training.md` | training loop with mixed precision, clipping, scheduler, early stopping and checkpoints; reproducibility; debugging order |
| `references/production.md` | packaging and serving, training-serving skew, drift monitoring, retraining triggers, model card |

For financial time series, the `quantitative-finance` and `hedge-fund-blueprint`
skills add purged splits, cost-aware evaluation and multiple-testing corrections.
