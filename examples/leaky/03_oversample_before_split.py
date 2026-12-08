"""Leak: the minority class is oversampled before the split.

Oversampling copies minority rows. When it runs before the split, many test rows are
exact copies of training rows, and the model is graded on rows it memorised.
"""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

X, y = make_classification(
    n_samples=3000, n_features=20, n_informative=4, weights=[0.95], flip_y=0.03, random_state=0
)

minority = y == 1
X_up, y_up = resample(X[minority], y[minority], n_samples=int((~minority).sum()), random_state=0)
X_balanced = np.vstack([X[~minority], X_up])
y_balanced = np.concatenate([y[~minority], y_up])

X_train, X_test, y_train, y_test = train_test_split(
    X_balanced, y_balanced, test_size=0.3, random_state=0, stratify=y_balanced
)
model = RandomForestClassifier(random_state=0).fit(X_train, y_train)
print(f"minority-class F1: {f1_score(y_test, model.predict(X_test)):.3f}")
