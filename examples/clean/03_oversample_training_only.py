"""Fix: split first and oversample only the training rows."""

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

X, y = make_classification(
    n_samples=3000, n_features=20, n_informative=4, weights=[0.95], flip_y=0.03, random_state=0
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

minority = y_train == 1
X_up, y_up = resample(X_train[minority], y_train[minority], n_samples=int((~minority).sum()), random_state=0)
X_train_bal = np.vstack([X_train[~minority], X_up])
y_train_bal = np.concatenate([y_train[~minority], y_up])

model = RandomForestClassifier(random_state=0).fit(X_train_bal, y_train_bal)
print(f"minority-class F1: {f1_score(y_test, model.predict(X_test)):.3f}")
