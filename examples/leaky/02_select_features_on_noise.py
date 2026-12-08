"""Leak: features are chosen using every label, then cross-validated.

The data is pure noise: 5,000 random features and random labels, so no model can do
better than 50%. Selecting the 20 features most correlated with the labels before
cross-validation still produces a high score.
"""

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5000))
y = rng.integers(0, 2, size=200)

selector = SelectKBest(f_classif, k=20)
X_selected = selector.fit_transform(X, y)

scores = cross_val_score(LogisticRegression(max_iter=1000), X_selected, y, cv=5)
print(f"cross-validated accuracy on random data: {scores.mean():.3f}")
