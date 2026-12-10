import unittest

import numpy as np
import pandas as pd

from datasets import bank_snapshot, fed_paths
from forecasting import DRIVERS, prepare_series
from model_validation import BENCHMARKS, WINDOW, assess_data, assess_models


class ModelValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bank = bank_snapshot()
        ratio = prepare_series(bank, "Report date", bank.columns[1], "QE")
        historic, cls.paths = fed_paths()
        cls.panel, cls.audit = assess_data(ratio, historic, cls.paths, DRIVERS)
        cls.results = assess_models(cls.panel, cls.paths, DRIVERS)

    def test_common_windows_and_benchmark_scores(self):
        rolling = self.results["rolling"]
        holdout = self.results["holdout"]
        self.assertLess(rolling["Quarter"].max(), holdout["Quarter"].min())
        self.assertTrue((rolling["Quarter"] > rolling["Origin"]).all())
        self.assertTrue((rolling.groupby(["Origin", "Model"]).size() == WINDOW).all())
        self.assertTrue((holdout.groupby("Model").size() == WINDOW).all())
        self.assertTrue(set(BENCHMARKS).issubset(holdout["Model"]))
        self.assertTrue(np.isfinite(self.results["holdout_scores"]["MAPE (%)"]).all())

    def test_reserved_actuals_do_not_select_or_drive_holdout_predictions(self):
        revised = self.panel.copy()
        revised.loc[revised.index[-WINDOW:], "Bank ratio"] += 2
        updated = assess_models(revised, self.paths, DRIVERS)
        self.assertEqual(self.results["finalists"], updated["finalists"])
        pd.testing.assert_series_equal(self.results["holdout"]["Forecast"], updated["holdout"]["Forecast"])
        self.assertFalse(updated["holdout"]["Actual"].equals(self.results["holdout"]["Actual"]))

    def test_scenario_horizon_and_driver_response(self):
        projections = self.results["projections"]
        for _, rows in projections.groupby("Model"):
            pd.testing.assert_index_equal(rows.index, self.paths["Baseline"].index)
            self.assertTrue(np.isfinite(rows[["Baseline", "Severely adverse"]]).all().all())
            self.assertFalse(np.allclose(rows["Baseline"], rows["Severely adverse"]))
        self.assertEqual(len(self.results["sensitivity"]), len(self.results["finalists"]) * len(DRIVERS))

    def test_incomplete_panel_prompts_reconciliation(self):
        panel = self.panel.copy()
        panel.loc[panel.index[10], "Bank ratio"] = np.nan
        with self.assertRaisesRegex(ValueError, "complete consecutive quarters"):
            assess_models(panel, self.paths, DRIVERS)


if __name__ == "__main__":
    unittest.main()
