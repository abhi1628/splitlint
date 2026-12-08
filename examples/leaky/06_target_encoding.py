"""Leak: a category is replaced by the mean target of its group, over all rows.

Each row's own price is part of its neighbourhood average. With small groups that
average gives the answer away, and it also carries test prices into training.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split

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

df["neighbourhood_price"] = df.groupby("neighbourhood")["price"].transform("mean")

X = df[["rooms", "area", "neighbourhood_price"]]
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

model = HistGradientBoostingRegressor(random_state=0).fit(X_train, y_train)
print(f"test R2: {model.score(X_test, y_test):.3f}")
