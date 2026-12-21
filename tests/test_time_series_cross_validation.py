"""Unit tests for date-grouped expanding-window fold construction."""
import unittest

import numpy as np
import pandas as pd

from python_files.time_series_cross_validation import build_expanding_date_folds


class ExpandingWindowFoldTests(unittest.TestCase):
    def test_folds_are_chronological_expanding_and_cover_each_date_once(self):
        # Multiple records per week represent multiple stores/departments.
        dates = pd.Series(pd.date_range("2020-01-03", periods=40, freq="7D").repeat(3))
        folds = build_expanding_date_folds(dates, n_splits=4, min_train_fraction=0.5)

        self.assertEqual(len(folds), 4)
        for fold in folds:
            train_dates = set(fold["train_dates"])
            validation_dates = set(fold["validation_dates"])
            self.assertTrue(train_dates)
            self.assertTrue(validation_dates)
            self.assertTrue(train_dates.isdisjoint(validation_dates))
            self.assertLess(max(train_dates), min(validation_dates))

        for index in range(len(folds) - 1):
            self.assertTrue(
                set(folds[index]["train_dates"]).issubset(
                    set(folds[index + 1]["train_dates"])
                )
            )

        covered = set(folds[0]["train_dates"])
        for fold in folds:
            covered.update(fold["validation_dates"])
        self.assertEqual(len(covered), 40)

    def test_rejects_too_few_dates(self):
        dates = pd.Series(pd.date_range("2020-01-01", periods=5, freq="D"))
        with self.assertRaises(ValueError):
            build_expanding_date_folds(
                dates, n_splits=4, min_train_fraction=0.8
            )


if __name__ == "__main__":
    unittest.main()
