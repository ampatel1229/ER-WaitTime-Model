"""Regression tests for the fitted models and their shared input contract."""

import json
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import train_er_wait_time as er


class Inputs(unittest.TestCase):
    def test_occupancy_boundaries(self):
        values = pd.Series([0, 0.4999, 0.5, 0.6999, 0.7, 0.8499, 0.85, 1])
        bands = er.occupancy_bands(values)
        self.assertEqual(bands.cat.codes.tolist(), [0, 0, 1, 1, 2, 2, 3, 3])
        with self.assertRaises(ValueError):
            er.occupancy_bands(pd.Series([1.2]))

    def test_invalid_scenarios(self):
        for field, value in [
            ("triage_level", 6),
            ("triage_level", 0),
            ("doctors_on_shift", 0),
            ("nurses_on_shift", -1),
            ("occupied_beds", 61),
            ("occupied_beds", -1),
            ("patients_arrived_last_hour", -1),
            ("queue_length", 2.5),
            ("hospital_id", "unknown"),
            ("timestamp", None),
            ("timestamp", "invalid"),
        ]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                er.row_from_input_dict({field: value})

    def test_training_and_live_features_are_identical(self):
        visits = er.load_data()
        grouped = visits.groupby("hospital_id").head(2)
        expected, _ = er.preprocess_dataframe(grouped)
        for idx, row in grouped.iterrows():
            actual = er.preprocess_single_row(er.row_from_input_dict(row.to_dict()))
            pd.testing.assert_series_equal(expected.loc[idx], actual.iloc[0], check_names=False)

    def test_timestamp_and_ratios_override_stale_columns(self):
        raw = er.row_from_input_dict(
            {"timestamp": "2025-01-05 01:25:00", "occupied_beds": 30, "queue_length": 1}
        )
        frame = er.add_engineered_features(raw.assign(is_weekend=0, bed_occupancy_rate=1))
        self.assertEqual(frame.is_weekend[0], 1)
        self.assertEqual(frame.is_flu_season[0], 1)
        self.assertEqual(frame.bed_occupancy_rate[0], 0.5)
        self.assertEqual(frame.patients_per_staff[0], 1)


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {k: er.load_model_bundle(k) for k in er.NAMES}
        cls.report = json.loads(er.METRICS_PATH.read_text())
        df = er.load_data()
        X, y = er.preprocess_dataframe(df)
        cls.train, cls.test, _, cls.y = train_test_split(
            X, y, test_size=0.2, random_state=er.RANDOM_STATE
        )
        cls.train = cls.train.assign(timestamp=df.loc[cls.train.index, "timestamp"])

    def test_saved_scores_use_the_served_predictions(self):
        self.assertEqual(len(self.test), 4000)
        for key, model in self.models.items():
            pred = model.predict(self.test)
            self.assertTrue(np.isfinite(pred).all())
            self.assertTrue((pred >= 0).all())
            errors = pred - self.y.to_numpy()
            metrics = self.report["metrics"][er.NAMES[key]]
            self.assertAlmostEqual(metrics["mae"], np.mean(abs(errors)))
            self.assertAlmostEqual(metrics["rmse"], np.sqrt(np.mean(errors**2)))
            self.assertAlmostEqual(
                metrics["r2"], 1 - (errors**2).sum() / ((self.y - self.y.mean()) ** 2).sum()
            )
            for name, value in model.metrics.items():
                self.assertAlmostEqual(metrics[name], value)
        scores = self.report["metrics"]
        self.assertEqual(
            self.report["best_model"], min(scores, key=lambda model: scores[model]["rmse"])
        )

    def test_negative_outputs_are_floored(self):
        model = self.models["lr"]
        raw = model.model.predict(model.preprocessor.transform(self.test))
        self.assertGreater((raw < 0).sum(), 0)
        np.testing.assert_allclose(model.predict(self.test), np.maximum(0, raw), atol=1e-9)

    def test_empty_and_near_empty(self):
        for model in self.models.values():
            data = pd.concat(
                [
                    er.row_from_input_dict({"occupied_beds": n, "queue_length": 0})
                    for n in (0, 1, 2, 3)
                ],
                ignore_index=True,
            )
            vals = model.predict(er.preprocess_single_row(data))
            self.assertEqual(vals[0], 0)
            self.assertTrue((vals < 30).all(), vals)
            self.assertTrue((vals >= 0).all())

    def test_training_ranges_use_only_training_rows(self):
        expected = er.training_ranges(self.train)
        for b in self.models.values():
            self.assertEqual(b.training_ranges, expected)

    def test_warning_thresholds_and_api(self):
        b = self.models["lr"]
        for attrs, expected in [
            ({}, False),
            ({"queue_length": 40}, True),
            ({"timestamp": "2026-01-01"}, True),
            ({"hospital_id": "H06", "doctors_on_shift": 8}, True),
        ]:
            row = er.add_engineered_features(er.row_from_input_dict(attrs)).iloc[0]
            self.assertEqual(bool(er.range_warnings(row, b.training_ranges)), expected)
        with self.assertWarns(UserWarning):
            self.assertEqual(er.predict_wait_time({"occupied_beds": 0, "queue_length": 0}, b), 0)

    def test_all_hospitals_and_triage_levels(self):
        for m in self.models.values():
            for hospital_id in m.training_ranges:
                data = pd.concat(
                    [
                        er.row_from_input_dict({"hospital_id": hospital_id, "triage_level": t})
                        for t in range(1, 6)
                    ],
                    ignore_index=True,
                )
                estimates = m.predict(er.preprocess_single_row(data))
                self.assertTrue(np.isfinite(estimates).all())
                self.assertGreater(estimates[-1], estimates[0])

    def test_unknown_model_rejected(self):
        with self.assertRaises(ValueError):
            er.load_model_bundle("invalid")
