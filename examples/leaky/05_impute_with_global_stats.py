"""Leak: missing values and scaling use statistics of the whole dataset.

fillna(df.mean()) and (X - X.mean()) / X.std() look harmless, but both are computed
over the test rows too.
"""

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

df = load_diabetes(as_frame=True).frame
rng = np.random.default_rng(0)
for column in ["bmi", "bp", "s5"]:
    df.loc[rng.random(len(df)) < 0.2, column] = np.nan

df = df.fillna(df.mean())
features = df.drop(columns="target")
features = (features - features.mean()) / features.std()

X_train, X_test, y_train, y_test = train_test_split(features, df["target"], test_size=0.3, random_state=0)
model = Ridge(alpha=1.0).fit(X_train, y_train)
print(f"test R2: {model.score(X_test, y_test):.3f}")
