"""Synthetic loan applications with a known default mechanism."""
import numpy as np
import pandas as pd


def make_applications(n=40_000, seed=3, drift=False):
    rng = np.random.default_rng(seed)
    age = rng.integers(19, 75, n)
    income = rng.lognormal(8.2, 0.55, n)
    utilization = np.clip(rng.beta(2, 3.5, n) + (0.15 if drift else 0), 0, 1.5)
    delinq = np.minimum(rng.poisson(0.55 if drift else 0.35, n), 3)
    tenure_months = rng.integers(0, 240, n)
    employment = rng.choice(["salaried", "self_employed", "unemployed", "retired"],
                            n, p=[0.55, 0.2, 0.08, 0.17])

    logit = (-3.1
             - 0.025 * (age - 40)
             - 0.5 * np.log(income / 3500)
             + 2.0 * utilization
             + 0.55 * delinq
             - 0.004 * tenure_months
             + np.select([employment == "unemployed", employment == "self_employed"], [0.9, 0.25], 0))
    p = 1 / (1 + np.exp(-logit))
    y = rng.binomial(1, p)
    df = pd.DataFrame(dict(age=age, income=income.round(0), utilization=utilization.round(3),
                           delinq=delinq, tenure_months=tenure_months, employment=employment))
    df.loc[rng.random(n) < 0.06, "income"] = np.nan
    df["default"] = y
    return df
