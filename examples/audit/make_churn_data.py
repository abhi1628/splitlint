"""Generate the synthetic churn data used by the notebooks and the audit examples.

Writes to examples/data/:
    churn.csv                  all rows, one row per customer per monthly snapshot
    churn_train_random.csv     random 75/25 row split of churn.csv (leaky)
    churn_test_random.csv
    churn_train_clean.csv      split by customer signup date, without leaky columns
    churn_test_clean.csv

The leaks planted in churn.csv:
    record_id                  row number assigned in time order
    cancellation_fee_charged   only set once a customer has already churned
    repeated customers         up to four snapshots per customer
    duplicate rows             about 2% of rows were exported twice

Run from the repository root:  python examples/audit/make_churn_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data"


def build(n_customers: int = 1500, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    signup = pd.Timestamp("2019-01-01") + pd.to_timedelta(rng.integers(0, 730, n_customers), unit="D")
    customers = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n_customers)],
            "signup_date": signup,
            "contract": rng.choice(["monthly", "one_year", "two_year"], n_customers, p=[0.55, 0.25, 0.2]),
            "region": rng.choice(["north", "south", "east", "west"], n_customers),
            "payment_method": rng.choice(["card", "bank_transfer", "invoice"], n_customers),
            "monthly_charges": rng.normal(65, 20, n_customers).clip(15, 140).round(2),
        }
    )
    rows = []
    for customer in customers.itertuples(index=False):
        for snapshot in range(rng.integers(1, 5)):
            tenure = int(rng.integers(1, 48)) + snapshot * 3
            calls = int(rng.poisson(1.5 + (customer.contract == "monthly")))
            logit = (
                -1.2
                + 1.1 * (customer.contract == "monthly")
                - 0.9 * (customer.contract == "two_year")
                + 0.018 * (customer.monthly_charges - 65)
                - 0.035 * tenure
                + 0.35 * calls
                + rng.normal(0, 0.6)
            )
            churned = int(rng.random() < 1 / (1 + np.exp(-logit)))
            rows.append(
                {
                    **customer._asdict(),
                    "snapshot_date": customer.signup_date + pd.Timedelta(days=30 * tenure),
                    "tenure_months": tenure,
                    "support_calls": calls,
                    "data_usage_gb": round(float(rng.gamma(2.0, 6.0)), 1),
                    "cancellation_fee_charged": round(
                        float(churned * rng.uniform(20, 60) * (rng.random() < 0.97)), 2
                    ),
                    "churned": churned,
                }
            )
    df = pd.DataFrame(rows).sort_values("snapshot_date").reset_index(drop=True)
    df.loc[rng.random(len(df)) < 0.05, "monthly_charges"] = np.nan
    duplicates = df.sample(frac=0.02, random_state=seed)
    df = pd.concat([df, duplicates]).sort_values("snapshot_date").reset_index(drop=True)
    df.insert(0, "record_id", np.arange(1, len(df) + 1))
    return df


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = build()
    df.to_csv(OUT / "churn.csv", index=False)

    shuffled = df.sample(frac=1.0, random_state=0)
    cut = int(len(shuffled) * 0.75)
    shuffled.iloc[:cut].to_csv(OUT / "churn_train_random.csv", index=False)
    shuffled.iloc[cut:].to_csv(OUT / "churn_test_random.csv", index=False)

    clean = df.drop(columns=["record_id", "cancellation_fee_charged", "snapshot_date"]).drop_duplicates()
    cutoff = clean["signup_date"].quantile(0.75)
    clean[clean["signup_date"] <= cutoff].to_csv(OUT / "churn_train_clean.csv", index=False)
    clean[clean["signup_date"] > cutoff].to_csv(OUT / "churn_test_clean.csv", index=False)
    print(f"wrote {len(df):,} rows to {OUT}")


if __name__ == "__main__":
    main()
