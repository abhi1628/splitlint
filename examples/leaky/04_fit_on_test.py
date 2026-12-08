"""Leak: transformers are fitted on test data.

The scaler is refitted on the test set, and PCA is fitted on train and test stacked
together. Both let the test set shape the features the model is scored on.
"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)

pca = PCA(n_components=20, random_state=0)
pca.fit(np.vstack([X_train, X_test]))
X_train_pca = pca.transform(X_train)
X_test_pca = pca.transform(X_test)

model = LogisticRegression(max_iter=2000).fit(X_train_pca, y_train)
print(f"test accuracy: {model.score(X_test_pca, y_test):.3f}")
