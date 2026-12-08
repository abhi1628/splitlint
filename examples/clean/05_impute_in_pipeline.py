"""Fix: SimpleImputer and StandardScaler in a pipeline, fitted after the split."""

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = load_diabetes(as_frame=True).frame
rng = np.random.default_rng(0)
for column in ["bmi", "bp", "s5"]:
    df.loc[rng.random(len(df)) < 0.2, column] = np.nan

X = df.drop(columns="target")
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

model = make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), Ridge(alpha=1.0))
model.fit(X_train, y_train)
print(f"test R2: {model.score(X_test, y_test):.3f}")
