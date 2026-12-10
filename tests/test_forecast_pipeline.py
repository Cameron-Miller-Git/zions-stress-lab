import unittest

import numpy as np
import pandas as pd

from datasets import bank_snapshot
from diagnostics import explore, stationarity_verdict
from forecasting import prepare_series
from univariate import MODELS, compare_forecasts


class ForecastPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = bank_snapshot()
        cls.history = prepare_series(frame, "Report date", frame.columns[1], "QE")
        cls.train = cls.history.iloc[:-8]

    def test_quarterly_diagnostics(self):
        components, correlations, tests = explore(self.train, 4)
        self.assertEqual(list(components), ["Observed", "Trend", "Seasonal", "Residual"])
        pd.testing.assert_index_equal(components.index, self.train.index)
        self.assertEqual(list(correlations), ["ACF", "PACF"])
        self.assertEqual(list(tests.index), ["ADF", "KPSS"])
        self.assertTrue(stationarity_verdict(tests))

    def test_univariate_models_and_fixed_origin(self):
        original, issues = compare_forecasts(self.train, self.history, 8, 6, MODELS, 4)
        self.assertFalse(issues)
        self.assertEqual(set(original), set(MODELS))
        revised = self.history.copy()
        revised.iloc[-8:] += 1
        updated, _ = compare_forecasts(self.train, revised, 8, 6, MODELS, 4)
        for model, (spec, holdout, future) in original.items():
            self.assertEqual(len(holdout), 8)
            self.assertEqual(len(future), 6)
            self.assertTrue(np.isfinite(future).all())
            self.assertEqual(updated[model][0], spec)
            np.testing.assert_allclose(updated[model][1], holdout)

    def test_nonseasonal_and_constant_series(self):
        flat = pd.Series(np.ones(24))
        components, correlations, tests = explore(flat, 0)
        self.assertIsNone(components)
        self.assertIsNone(correlations)
        self.assertIsNone(tests)
        results, messages = compare_forecasts(flat.iloc[:-4], flat, 4, 3, MODELS, 0)
        self.assertEqual(set(results), {"Last value", "Random Forest"})
        self.assertEqual(set(messages), {"ARIMA", "SARIMA", "ETS"})


if __name__ == "__main__":
    unittest.main()
