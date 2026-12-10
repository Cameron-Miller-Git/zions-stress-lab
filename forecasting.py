"""Time-ordered forecasts and Fed scenario sensitivity models."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

MODELS = ("Last value", "Damped Holt", "Random forest")
DRIVERS = ("Real GDP growth", "Unemployment rate", "3-month Treasury rate")


def parse_dates(values):
    text = values.astype("string").str.strip()
    quarters = text.str.fullmatch(r"\d{4}\s*[Qq][1-4]", na=False)
    dates = pd.to_datetime(text.where(~quarters), format="mixed", errors="coerce", utc=True).dt.tz_convert(None).copy()
    dates.loc[quarters] = pd.PeriodIndex(text[quarters].str.replace(" ", "").str.upper(), freq="Q").to_timestamp(how="end").normalize()
    return dates


def prepare_series(frame, date_column, target, frequency):
    dates = parse_dates(frame[date_column])
    values = pd.to_numeric(frame[target], errors="coerce").replace([np.inf, -np.inf], np.nan)
    series = pd.Series(values.to_numpy(dtype=float, na_value=np.nan), index=pd.DatetimeIndex(dates))
    series = series[series.index.notna()].sort_index()
    if series.empty:
        raise ValueError("Choose a date column with recognizable dates.")
    # Consolidate multiple observations in the same period.
    series = series.resample(frequency).mean()
    if series.empty or not series.notna().any():
        raise ValueError("Choose a target containing numeric values.")
    return series.loc[series.first_valid_index():series.last_valid_index()]


def lag_features(values):
    return [values[-1], values[-2], values[-4], np.mean(values[-4:])]


def forecast(train, steps, model):
    values = list(np.asarray(train, dtype=float))
    if len(values) < 12 or not np.isfinite(values).all():
        raise ValueError("Training requires at least 12 consecutive numeric periods.")
    if np.ptp(values) <= 1e-12 or model == "Last value":
        return np.repeat(values[-1], steps)
    if model == "Damped Holt":
        fit = ExponentialSmoothing(values, trend="add", damped_trend=True,
                                   initialization_method="estimated").fit()
        return np.asarray(fit.forecast(steps))
    features = [lag_features(values[:i]) for i in range(4, len(values))]
    fit = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42)
    fit.fit(features, values[4:])
    for _ in range(steps):
        values.append(float(fit.predict([lag_features(values)])[0]))
    return np.asarray(values[-steps:])


def scores(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    observed = np.isfinite(actual) & np.isfinite(predicted)
    actual, error = actual[observed], predicted[observed] - actual[observed]
    nonzero = ~np.isclose(actual, 0, atol=1e-12, rtol=0)
    return {
        "RMSE": np.sqrt(np.mean(error ** 2)) if observed.any() else np.nan,
        "MAE": np.mean(np.abs(error)) if observed.any() else np.nan,
        "MAPE (%)": 100 * np.mean(np.abs(error[nonzero] / actual[nonzero])) if nonzero.any() else np.nan,
        "Scored periods": int(observed.sum()),
        "MAPE periods": int(nonzero.sum()),
    }


def scenario_forecasts(bank, historic, paths, drivers, holdout):
    """Compare models with identical lagged bank and same-quarter macro inputs."""
    sample = historic[list(drivers)].join(bank.rename("target"), how="inner").sort_index()
    sample = sample.asfreq("QE")
    sample["prior"] = sample["target"].shift()
    if len(sample) - holdout < 17 or sample["target"].isna().any():
        raise ValueError("Scenario analysis needs a consecutive quarterly bank history with at least 17 quarters before the holdout.")
    columns = ["prior", *drivers]
    pretest, test = sample.iloc[:-holdout], sample.iloc[-holdout:]
    models = {
        "Macro Ridge": make_pipeline(StandardScaler(), Ridge(alpha=5)),
        "Macro Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=4, min_samples_leaf=4, random_state=42
        ),
    }

    def train(model, frame):
        usable = frame.dropna(subset=[*columns, "target"])
        if len(usable) < 16:
            raise ValueError("At least 16 aligned training quarters are required.")
        model.fit(usable[columns], usable["target"])

    def project(model, path, prior):
        result = []
        for _, row in path[list(drivers)].iterrows():
            inputs = pd.DataFrame([[prior, *row]], columns=columns)
            prior = float(model.predict(inputs)[0])
            result.append(prior)
        return pd.Series(result, index=path.index)

    start = pretest["target"].iloc[-1]
    backtest = pd.DataFrame({"Actual": test["target"], "Last value": start}, index=test.index)
    for label, model in models.items():
        train(model, pretest)
        backtest[label] = project(model, test, start)
        train(model, sample)
    metrics = pd.DataFrame([
        {"Model": label, **scores(backtest["Actual"], backtest[label])}
        for label in (*models, "Last value")
    ])

    last = sample.index[-1]
    aligned_paths = {}
    for label, future in paths.items():
        bridge = historic.loc[(historic.index > last) & (historic.index < future.index[0])]
        combined = pd.concat([bridge, future])
        expected = pd.date_range(last + pd.offsets.QuarterEnd(), future.index[-1], freq="QE")
        if not combined.index.equals(expected) or combined[list(drivers)].isna().any().any():
            raise ValueError("Bank history and Fed paths must connect through consecutive quarters.")
        aligned_paths[label] = combined
    comparisons = {
        model_label: pd.DataFrame({
            path_label: project(model, aligned_paths[path_label], sample["target"].iloc[-1]).reindex(future.index)
            for path_label, future in paths.items()
        })
        for model_label, model in models.items()
    }
    return comparisons, metrics, backtest
