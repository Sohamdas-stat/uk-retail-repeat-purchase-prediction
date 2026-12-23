"""Rebuild the 180-day BART predictions after running cleaning notebook 01."""
from pathlib import Path
import numpy as np
import pandas as pd

STUDY = Path(__file__).resolve().parents[1] / "data/processed/retail_study"
FEATURES = ["log2_spend", "log2_products", "weekend"]


def cohort(study):
    history = pd.read_csv(study / "adjusted_purchase_days.csv", parse_dates=["day"])
    uk = history.loc[history.country.eq("United Kingdom")].sort_values(["customer", "day"])
    first = uk.assign(next_day=uk.groupby("customer").day.shift(-1)).drop_duplicates("customer")
    first = first[first.day.between(uk.day.min() + pd.Timedelta(days=180),
                                    uk.day.max() - pd.Timedelta(days=91))].copy()
    first = first.sort_values(["day", "customer"])
    first["repeat90"] = (first.next_day - first.day).dt.days.between(1, 90)
    first["log2_spend"] = np.log2(first.spend)
    first["log2_products"] = np.log2(first.products)
    first["weekend"] = first.day.dt.dayofweek.ge(5).astype(int)
    train = first.loc[first.day <= "2010-12-31"]
    test = first.loc[first.day >= "2011-04-01"]
    assert (len(train), len(test), test.repeat90.sum()) == (1480, 486, 220)
    return train, test


def main():
    from bartz.BART import mc_gbart
    import arviz as az

    train, test = cohort(STUDY)
    for warm, draws, seed in [(4000, 4000, 2206), (8000, 12000, 12206), (12000, 24000, 32206)]:
        fit = mc_gbart(train[FEATURES].to_numpy(), train.repeat90.to_numpy(dtype=bool),
                       x_test=test[FEATURES].to_numpy(), type="pbart", ntree=50, k=2,
                       base=.95, power=2, offset=0, usequants=True, numcut=100,
                       mc_cores=4, nskip=warm, ndpost=4*draws, keepevery=2,
                       printevery=None, seed=seed)
        samples = np.asarray(fit.prob_test).reshape(4, draws, len(test))
        rhat, ess = np.max(az.rhat(samples)), np.min(az.ess(samples))
        print(f"Max R-hat {rhat:.5f}, minimum ESS {ess:.1f}")
        if rhat < 1.01 and ess >= 400:
            break
    else:
        raise RuntimeError("BART diagnostics failed. Inspect chain mixing before reporting.")
    out = STUDY / "uk_bayesian/lookback_180_test_2011-04-01"
    out.mkdir(parents=True, exist_ok=True)
    flat = samples.reshape(-1, len(test))
    low, high = np.quantile(flat, [.025, .975], axis=0)
    pd.DataFrame({"Days": 180, "customer": test.customer.to_numpy(),
                  "mean_p": flat.mean(axis=0, dtype=float), "low_p": low, "high_p": high}
                 ).to_csv(out / "bart_predictions_intervals.csv", index=False)
    pd.DataFrame([{"Days": 180, "Train n": len(train), "Max Rhat": rhat, "Min ESS": ess,
                   "Warmup per chain": warm, "Saved per chain": draws, "Pass": True}]
                 ).to_csv(out / "bart_diagnostics.csv", index=False)


if __name__ == "__main__":
    main()
