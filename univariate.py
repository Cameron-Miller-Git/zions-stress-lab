"""Comparable holdout and future forecasts for univariate model families."""
import warnings

import numpy as np
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel

from diagnostics import stationarity
from forecasting import forecast

MODELS = ("Last value", "ARIMA", "SARIMA", "ETS", "Random Forest")
MIN_SARIMA_PERIODS = 24
MAX_SARIMA_SEASON = 24


def seasonal_eligibility(length, period):
    return 2 <= period <= MAX_SARIMA_SEASON and length >= max(MIN_SARIMA_PERIODS, 3 * period)


def specifications(model, values, period):
    if model == "ETS":
        choices = [(None, False, None), ("add", False, None), ("add", True, None)]
        if period >= 2 and len(values) >= 3 * period:
            choices += [(None, False, "add"), ("add", True, "add")]
        return choices
    tests = stationarity(values)
    d = int(tests is not None and tests.loc["ADF", "p-value"] >= 0.05
            and tests.loc["KPSS", "p-value"] < 0.05)
    if model == "ARIMA":
        return [((p, d, q), (0, 0, 0, 0)) for p, q in [(0, 0), (1, 0), (0, 1), (1, 1)]]
    return [
        ((1, d, 0), (1, 0, 0, period)),
        ((0, d, 1), (0, 0, 1, period)),
        ((0, d, 1), (1, 0, 0, period)),
    ]


def fit_specification(model, values, specification, period):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.filterwarnings("ignore", message="Non-(stationary|invertible) starting")
        if model == "ETS":
            trend, damped, seasonal = specification
            return ETSModel(
                values, error="add", trend=trend, damped_trend=damped, seasonal=seasonal,
                seasonal_periods=period if seasonal else None,
            ).fit(disp=False)
        order, seasonal_order = specification
        return ARIMA(values, order=order, seasonal_order=seasonal_order).fit(method_kwargs={"maxiter": 80})


def fitted_forecast(model, values, specification, period, steps):
    fitted = fit_specification(model, values, specification, period)
    forecast_values = np.asarray(fitted.forecast(steps))
    if not fitted.mle_retvals.get("converged", True) or not np.isfinite(forecast_values).all():
        raise ValueError("Select a longer training window to support a stable fit.")
    return fitted.aicc, forecast_values


def specification_label(model, specification, period):
    if model == "ETS":
        trend, damped, seasonal = specification
        label = f"ETS(A, {'Ad' if damped else 'A' if trend else 'N'}, {'A' if seasonal else 'N'})"
        return f"{label} · cycle {period}" if seasonal else label
    order, seasonal = specification
    return f"SARIMA{order} × {seasonal[:3]}[{period}]" if model == "SARIMA" else f"ARIMA{order}"


def compare_forecasts(train, history, test_steps, future_steps, models, period):
    """Select specifications on training AICc and refit them to project future periods."""
    train_values = train.to_numpy(dtype=float)
    full_values = history.to_numpy(dtype=float)
    if len(train) < 12 or not np.isfinite(train_values).all():
        raise ValueError("Use at least 12 consecutive numeric training periods.")
    results, messages = {}, {}
    fit_errors = (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError)
    for model in models:
        if model == "SARIMA" and not seasonal_eligibility(len(train), period):
            messages[model] = "Select a cycle of 2–24 periods and at least 24 training observations spanning three cycles."
            continue
        future = None
        if model in {"Last value", "Random Forest"}:
            test = forecast(train, test_steps, model)
            label = "Most recent observation" if model == "Last value" else "Lags 1, 2, 4 and trailing mean"
            if np.isfinite(full_values).all():
                future = forecast(history, future_steps, model)
        elif np.ptp(train_values) <= 1e-12:
            messages[model] = "Use the last-value benchmark for a constant training series."
            continue
        else:
            choices = []
            for spec in specifications(model, train_values, period):
                try:
                    aicc, prediction = fitted_forecast(model, train_values, spec, period, test_steps)
                except fit_errors:
                    continue
                if np.isfinite(aicc):
                    choices.append((aicc, spec, prediction))
            if not choices:
                messages[model] = "Expand the training window or select another model to obtain a converged fit."
                continue
            _, best, test = min(choices, key=lambda choice: choice[0])
            label = specification_label(model, best, period)
            if np.isfinite(full_values).all():
                try:
                    _, future = fitted_forecast(model, full_values, best, period, future_steps)
                except fit_errors:
                    pass
        if future is None:
            messages[model] = "Holdout results are available. Use a continuous history and a converged fit for future projections."
        results[model] = (label, test, future)
    return results, messages
