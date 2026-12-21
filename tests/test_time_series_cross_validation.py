"""Unit tests for date-grouped expanding-window fold construction."""
import unittest
import pandas as pd

from python_files.time_series_cross_validation import build_expanding_date_folds


class ExpandingWindowFoldTests(unittest.TestCase):
    def test_folds_are_chronological_and_date_grouped(self):
        dates = pd.Series(pd.date_range("2020-01-03", periods=40, freq="7D").repeat(3))
        folds = build_expanding_date_folds(dates, n_splits=4, min_train_fraction=0.5)
        self.assertEqual(len(folds), 4)
        for fold in folds:
            train_dates = set(fold["train_dates"])
            validation_dates = set(fold["validation_dates"])
            self.assertTrue(train_dates)
            self.assertTrue(validation_dates)
            self.assertFalse(train_dates & validation_dates)
            self.assertLess(max(train_dates), min(validation_dates))
            # Date-level split guarantees a date is never partially split.
            self.assertTrue(all(pd.Timestamp(d) in train_dates or pd.Timestamp(d) in validation_dates
                                for d in fold["train_dates"]))
        self.assertTrue(
            all(
                set(folds[i]["train_dates"]).issubset(set(folds[i + 1]["train_dates"]))
                for i in range(len(folds) - 1)
            )
        )

    def test_rejects_too_few_dates(self):
        with self.assertRaises(ValueError):
            build_expanding_date_folds(
                pd.Series(pd.date_range("2020-01-01", periods=5, freq="D")),
                n_splits=4,
                min_train_fraction=0.8,
            )


if __name__ == "__main__":
    unittest.main()
