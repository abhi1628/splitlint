"""Rule catalogue for the static checker."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    code: str
    name: str
    summary: str
    fix: str


RULES: dict[str, Rule] = {
    rule.code: rule
    for rule in [
        Rule(
            "SL101",
            "preprocessing-before-split",
            "A transformer (scaler, imputer, encoder, PCA, vectorizer) is fitted on data "
            "that is later split, so test-set statistics leak into training.",
            "Split first and fit the transformer on the training part only, or put it in a "
            "Pipeline so cross-validation refits it per fold.",
        ),
        Rule(
            "SL102",
            "feature-selection-before-split",
            "Features are selected using the target on data that is later split. The "
            "selection has already seen the test labels.",
            "Do feature selection inside a Pipeline, after the split.",
        ),
        Rule(
            "SL103",
            "resampling-before-split",
            "Over- or under-sampling runs before the split, so copies or synthetic "
            "neighbours of training rows end up in the test set.",
            "Resample the training part only. With imbalanced-learn, use its Pipeline.",
        ),
        Rule(
            "SL104",
            "model-fit-on-unsplit-data",
            "A model is fitted on the full dataset and then evaluated on part of it.",
            "Fit on the training part. Refit on all data only after evaluation is finished.",
        ),
        Rule(
            "SL201",
            "fit-on-test-data",
            "fit, fit_transform or fit_resample receives test data, including as an "
            "eval_set for early stopping.",
            "Fit on training data only and use transform or predict on the test set. Hold "
            "out a separate validation set for early stopping.",
        ),
        Rule(
            "SL202",
            "model-selection-on-test",
            "A loop refits a model for each hyperparameter value and scores every fit on the "
            "test set, so the test score of the chosen setting is optimistic.",
            "Choose settings with cross-validation or a validation set (GridSearchCV on the "
            "training data) and score only the final model on the test set.",
        ),
        Rule(
            "SL301",
            "global-statistic-before-split",
            "A statistic of the whole dataset (mean, std, min, max, median, quantile) is "
            "used to transform it before the split.",
            "Compute the statistic on the training part, or use SimpleImputer or "
            "StandardScaler inside a Pipeline.",
        ),
        Rule(
            "SL302",
            "target-derived-feature",
            "A feature is built from the target column (for example a groupby mean of the "
            "target) before the split.",
            "Compute target encodings on training folds only, for example with "
            "sklearn.preprocessing.TargetEncoder inside a Pipeline.",
        ),
    ]
}
