"""Fix: TargetEncoder inside the pipeline, fitted on training rows with internal
cross-fitting so a row never sees its own target."""

import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import TargetEncoder

rng = np.random.default_rng(0)
n = 4000
df = pd.DataFrame(
    {
        "neighbourhood": rng.integers(0, 1500, n).astype(str),
        "rooms": rng.integers(1, 7, n),
        "area": rng.normal(90, 30, n).clip(20),
    }
)
df["price"] = 1500 * df["area"] + 20000 * df["rooms"] + rng.normal(0, 60000, n)

X = df[["neighbourhood", "rooms", "area"]]
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

encode = make_column_transformer((TargetEncoder(random_state=0), ["neighbourhood"]), remainder="passthrough")
model = make_pipeline(encode, HistGradientBoostingRegressor(random_state=0))
model.fit(X_train, y_train)
print(f"test R2: {model.score(X_test, y_test):.3f}")
