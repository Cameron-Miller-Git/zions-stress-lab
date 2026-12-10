"""Rolling-origin development, benchmark comparison and Fed scenario projections."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forecasting import scores

WINDOW = 8
MIN_TRAIN = 36
BENCHMARKS = ("Last value", "Seasonal last value", "Bank-only Ridge")


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    lags: tuple[int, ...]
    estimator: object
    percentage_weights: bool = False


def candidates():
    return (
        Candidate("Ridge · lag 1 · α 5", "Ridge", (1,), make_pipeline(StandardScaler(), Ridge(alpha=5))),
        Candidate("Ridge · lags 1, 4 · α 5", "Ridge", (1, 4), make_pipeline(StandardScaler(), Ridge(alpha=5))),
        Candidate("Ridge · lags 1, 4 · α 20", "Ridge", (1, 4), make_pipeline(StandardScaler(), Ridge(alpha=20))),
        Candidate("Huber · lag 1", "Huber", (1,), make_pipeline(StandardScaler(), HuberRegressor(max_iter=2000))),
        Candidate("Huber · lags 1, 4", "Huber", (1, 4), make_pipeline(StandardScaler(), HuberRegressor(max_iter=2000))),
        Candidate("Random Forest · depth 3", "Random Forest", (1, 4), RandomForestRegressor(
            n_estimators=100, max_depth=3, min_samples_leaf=4, random_state=42
        )),
        Candidate("Random Forest · depth 5", "Random Forest", (1, 4), RandomForestRegressor(
            n_estimators=100, max_depth=5, min_samples_leaf=4, random_state=42
        )),
        Candidate("Gradient Boosting · depth 1", "Gradient Boosting", (1, 4), GradientBoostingRegressor(
            loss="absolute_error", n_estimators=80, learning_rate=0.05, max_depth=1, min_samples_leaf=5, random_state=42
        )),
        Candidate("Gradient Boosting · depth 2", "Gradient Boosting", (1, 4), GradientBoostingRegressor(
            loss="absolute_error", n_estimators=80, learning_rate=0.05, max_depth=2, min_samples_leaf=5, random_state=42
        )),
        Candidate("Gradient Boosting · percentage weighted", "Gradient Boosting", (1, 4), GradientBoostingRegressor(
            loss="absolute_error", n_estimators=80, learning_rate=0.05, max_depth=2, min_samples_leaf=5, random_state=42
        ), percentage_weights=True),
    )


def fit_candidate(candidate, train, drivers):
    """Fit on observed bank lags and contemporaneous macro data."""
    lags = candidate.lags
    lag_names = [f"Bank lag {lag}" for lag in lags]
    features = train[list(drivers)].assign(**{
        name: train["Bank ratio"].shift(lag) for name, lag in zip(lag_names, lags)
    }).iloc[max(lags):]
    target = train["Bank ratio"].iloc[max(lags):]
    options = {}
    if candidate.percentage_weights:
        floor = max(1e-12, 0.25 * target.abs().median())
        weights = 1 / target.abs().clip(lower=floor)
        options["sample_weight"] = weights / weights.mean()
    candidate.estimator.fit(features, target, **options)


def fitted_path(candidate, train, macro_path, drivers):
    fit_candidate(candidate, train, drivers)
    return project(candidate, train["Bank ratio"], macro_path, drivers)


def project(candidate, bank, macro_path, drivers):
    values = bank.iloc[-max(candidate.lags):].tolist()
    predictions = []
    columns = [*drivers, *(f"Bank lag {lag}" for lag in candidate.lags)]
    for macro in macro_path[list(drivers)].to_numpy():
        row = pd.DataFrame([[*macro, *(values[-lag] for lag in candidate.lags)]], columns=columns)
        value = float(candidate.estimator.predict(row)[0])
        values.append(value)
        predictions.append(value)
    return predictions


def benchmark_paths(train, test, benchmark_ridge):
    values = train["Bank ratio"]
    return dict(zip(BENCHMARKS, (
        np.repeat(values.iloc[-1], len(test)),
        np.resize(values.iloc[-4:].to_numpy(), len(test)),
        fitted_path(benchmark_ridge, train, test, ()),
    )))


def prediction_records(train, test, predictions):
    return pd.concat([
        pd.DataFrame({
            "Model": label, "Origin": train.index[-1], "Quarter": test.index,
            "Horizon": np.arange(1, len(test) + 1), "Actual": test["Bank ratio"].to_numpy(),
            "Forecast": values,
        })
        for label, values in predictions.items()
    ], ignore_index=True)


def performance(records, near_zero, group="Model"):
    results = []
    for label, rows in records.groupby(group, sort=False):
        actual, predicted = rows["Actual"], rows["Forecast"]
        error = predicted - actual
        denominator = actual.abs().sum()
        stable = actual.abs() >= near_zero
        results.append({
            group: label, **scores(actual, predicted),
            "MAPE above near-zero threshold (%)": scores(actual[stable], predicted[stable])["MAPE (%)"],
            "WAPE (%)": 100 * error.abs().sum() / denominator if denominator else np.nan,
            "Bias": error.mean(),
        })
    return pd.DataFrame(results).set_index(group)


def assess_data(bank, historic, paths, drivers):
    start = max(bank.index.min(), historic.index.min())
    cutoff = paths["Baseline"].index[0] - pd.offsets.QuarterEnd()
    if pd.isna(start) or start > cutoff:
        raise ValueError("Provide quarterly bank history with observations before the Fed scenario start.")
    index = pd.date_range(start, cutoff, freq="QE", name="Quarter")
    panel = historic[list(drivers)].reindex(index).assign(**{"Bank ratio": bank.reindex(index)})
    panel = panel[["Bank ratio", *drivers]].replace([np.inf, -np.inf], np.nan)
    audit = pd.DataFrame({
        "Observed quarters": panel.count(),
        "Missing quarters": panel.isna().sum(),
        "Minimum": panel.min(),
        "Median": panel.median(),
        "Maximum": panel.max(),
        "Exact zeros": panel.eq(0).sum(),
    })
    return panel, audit


def assess_models(panel, paths, drivers):
    """Select configurations on development folds and score a reserved final window."""
    minimum = MIN_TRAIN + 3 * WINDOW
    if len(panel) < minimum or panel.isna().any().any():
        raise ValueError(f"Provide at least {minimum} complete consecutive quarters through the scenario cutoff. Review the aligned data assessment.")
    for path in paths.values():
        expected = pd.date_range(panel.index[-1] + pd.offsets.QuarterEnd(), periods=len(path), freq="QE")
        if path.empty or not path.index.equals(expected) or not np.isfinite(path[list(drivers)]).all().all():
            raise ValueError("Provide consecutive scenario quarters with a value for each selected driver.")

    specs = candidates()
    bank_ridge = Candidate("Bank-only Ridge", "Benchmark", (1, 4), make_pipeline(StandardScaler(), Ridge(alpha=5)))
    development = panel.iloc[:-WINDOW]
    origins = range(len(development) - WINDOW, MIN_TRAIN - 1, -WINDOW)
    # Anchor complete, non-overlapping validation windows to the final holdout boundary.
    folds = []
    for end in reversed(origins):
        train, test = development.iloc[:end], development.iloc[end:end + WINDOW]
        predictions = {spec.name: fitted_path(spec, train, test, drivers) for spec in specs}
        predictions.update(benchmark_paths(train, test, bank_ridge))
        folds.append(prediction_records(train, test, predictions))
    rolling = pd.concat(folds, ignore_index=True)
    near_zero = max(1e-12, 0.1 * development["Bank ratio"].abs().median())
    development_scores = performance(rolling, near_zero)
    # MAPE selects candidates. MAE resolves ties and ranks samples with undefined MAPE.
    rank = development_scores.sort_values(["MAPE (%)", "MAE"], kind="stable")
    specs_by_name = {spec.name: spec for spec in specs}
    finalists = {}
    for name in rank.index:
        if name in specs_by_name:
            spec = specs_by_name[name]
            finalists.setdefault(spec.family, spec)

    test = panel.iloc[-WINDOW:]
    predictions = {name: fitted_path(spec, development, test, drivers) for name, spec in finalists.items()}
    predictions.update(benchmark_paths(development, test, bank_ridge))
    holdout = prediction_records(development, test, predictions)
    holdout_scores = performance(holdout, near_zero)
    scenarios, sensitivities = [], []
    for name, spec in finalists.items():
        fit_candidate(spec, panel, drivers)
        projections = {
            label: pd.Series(project(spec, panel["Bank ratio"], path, drivers), index=path.index)
            for label, path in paths.items()
        }
        scenarios.append(pd.DataFrame(projections).assign(Model=name))
        baseline = paths["Baseline"]
        for driver in drivers:
            shock = baseline.assign(**{driver: baseline[driver] + 1.0})
            stressed = project(spec, panel["Bank ratio"], shock, drivers)
            effect = np.asarray(stressed) - projections["Baseline"].to_numpy()
            sensitivities.append({
                "Model": name, "Driver": driver, "First quarter change": effect[0],
                "Final quarter change": effect[-1], "Largest absolute change": np.abs(effect).max(),
            })
    return {
        "development": development_scores.assign(**{"Family finalist": development_scores.index.isin(
            [spec.name for spec in finalists.values()]
        )}),
        "finalists": {name: spec.name for name, spec in finalists.items()},
        "rolling": rolling,
        "holdout": holdout,
        "holdout_scores": holdout_scores,
        "projections": pd.concat(scenarios).rename_axis("Quarter"),
        "sensitivity": pd.DataFrame(sensitivities).set_index(["Model", "Driver"]),
        "near_zero": near_zero,
    }


def driver_coverage(panel, paths, drivers):
    rows = []
    for label, path in paths.items():
        for driver in drivers:
            lo, hi = panel[driver].min(), panel[driver].max()
            values = path[driver]
            rows.append({
                "Scenario": label, "Driver": driver, "Historical low": lo, "Historical high": hi,
                "Scenario low": values.min(), "Scenario high": values.max(),
                "Quarters outside historical range": int(((values < lo) | (values > hi)).sum()),
            })
    return pd.DataFrame(rows).set_index(["Scenario", "Driver"])
