"""Exploratory diagnostics for regularly spaced training series."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


def stationarity(values):
    """Assess level stationarity with tests that have complementary null hypotheses."""
    if len(values) < 12 or np.ptp(values) <= 1e-12:
        return None
    try:
        adf_stat, adf_p, adf_lags, *_ = adfuller(values, regression="c", autolag="AIC")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InterpolationWarning)
            kpss_stat, kpss_p, kpss_lags, _ = kpss(values, regression="c", nlags="auto")
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return None
    if not np.isfinite([adf_stat, adf_p, kpss_stat, kpss_p]).all():
        return None
    return pd.DataFrame(
        {"Statistic": [adf_stat, kpss_stat], "p-value": [adf_p, kpss_p], "Lags": [adf_lags, kpss_lags]},
        index=["ADF", "KPSS"],
    )


def stationarity_verdict(tests):
    adf_rejects = tests.loc["ADF", "p-value"] < 0.05
    kpss_rejects = tests.loc["KPSS", "p-value"] < 0.05
    if adf_rejects and not kpss_rejects:
        return "Both tests support a stable level. Level-based models are a reasonable starting point."
    if not adf_rejects and kpss_rejects:
        return "Both tests favor checking first differences. The series can exhibit persistent level changes."
    return "The tests provide mixed evidence. Review the trend, potential breaks, and holdout performance."


def explore(train, period):
    values = train.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Select a continuous training window or apply forward fill to review the diagnostics.")
    components = None
    if period >= 2 and len(train) >= 2 * period:
        fit = STL(train, period=period, robust=True).fit()
        components = pd.DataFrame({
            "Observed": train, "Trend": fit.trend, "Seasonal": fit.seasonal, "Residual": fit.resid,
        }, index=train.index)
    correlations = None
    if len(values) >= 12 and np.ptp(values) > 1e-12:
        lags = min(40, len(values) // 2 - 1)
        correlations = pd.DataFrame({
            "ACF": acf(values, nlags=lags, fft=True)[1:],
            "PACF": pacf(values, nlags=lags, method="ywm")[1:],
        }, index=pd.RangeIndex(1, lags + 1, name="Lag"))
    return components, correlations, stationarity(values)
