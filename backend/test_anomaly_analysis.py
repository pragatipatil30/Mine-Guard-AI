"""Tests for feature extraction, score generation and anomaly API."""
import unittest
import numpy as np
from anomaly_analysis import extract_trace_features, score_profile_features, _robust_z
from app import app


class FeatureTests(unittest.TestCase):
    def test_features(self):
        data = np.array([[1, 1, 1, 1], [1, 1, 3, 3], [1, 1, 1, 1]], dtype=float)
        result = extract_trace_features(data, np.array([0., .1, .2]),
                                        np.array([0., 2.5, 5., 7.5]))
        self.assertEqual(result["trace_numbers"], [1, 2, 3])
        self.assertEqual(result["features"]["rms_amplitude"][0], 1.0)
        self.assertEqual(result["features"]["maximum_absolute_amplitude"][1], 3.0)
        self.assertEqual(len([k for k in result["features"] if k.startswith("window_")]), 2)
        self.assertGreater(result["features"]["local_rms_contrast"][1], 0)

    def test_axis_validation(self):
        with self.assertRaises(ValueError):
            extract_trace_features(np.ones((3, 4)), np.arange(2), np.arange(4))

    def test_baseline_ranks_an_outlier_and_is_bounded(self):
        data = np.ones((7, 20))
        data[3, 10:15] = 10
        result = extract_trace_features(data, np.arange(7), np.arange(20, dtype=float))
        scores = score_profile_features(result, include_isolation_forest=False)
        self.assertTrue(all(0 <= x < 1 for x in scores["baseline_scores"]))
        self.assertEqual(scores["baseline_ranked_trace_numbers"][0], 4)
        self.assertIsNone(scores["isolation_forest"]["scores"])


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_invalid_profile(self):
        self.assertEqual(self.client.get("/api/anomaly?profile=3").status_code, 400)

    def test_response_shape(self):
        response = self.client.get("/api/anomaly?profile=0")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["profile"]["id"], "0")
        self.assertEqual(body["dimensions"]["traces"], 51)
        self.assertEqual(len(body["traces"]), 51)
        self.assertIn("rms_amplitude", body["features"])
        self.assertIn("maximum_absolute_amplitude", body["features"])
        self.assertIn("baseline_anomaly", body)
        self.assertIn("isolation_forest", body)
        self.assertIn("disclaimer", body)
        self.assertIn("not a confirmed", body["disclaimer"].lower())


if __name__ == "__main__":
    unittest.main()

from anomaly_analysis import (
    _contiguous_spatial_folds,
    _pca_reconstruction_errors,
    score_pca_novelty,
)


class PcaNoveltyTests(unittest.TestCase):
    def make_features(self, traces=51):
        x = np.linspace(0, 2 * np.pi, traces)
        matrix = np.column_stack([
            np.sin(x), np.cos(x), 0.5 * np.sin(x), 2.0 * np.cos(x),
        ])
        matrix[traces // 2, 2] += 8.0
        return {
            "_feature_matrix": matrix,
            "_feature_names": ["f1", "f2", "f3", "f4"],
        }

    def test_fits_scaler_using_training_traces_only(self):
        train = np.array([[0., 2.], [2., 4.], [4., 6.]])
        heldout = np.array([[1000., -1000.]])
        _, fitted = _pca_reconstruction_errors(train, heldout, components=1)
        np.testing.assert_allclose(fitted["scaler_mean"], train.mean(axis=0))
        self.assertFalse(np.allclose(fitted["scaler_mean"], np.vstack([train, heldout]).mean(axis=0)))

    def test_spatial_folds_are_contiguous_and_buffered(self):
        folds = _contiguous_spatial_folds(20, 4, 2)
        heldout = []
        for train, test in folds:
            heldout.extend(test.tolist())
            for index in test:
                self.assertFalse(np.any(np.abs(train - index) <= 2))
            self.assertTrue(np.all(np.diff(test) == 1))
        self.assertEqual(sorted(heldout), list(range(20)))

    def test_scores_and_component_sensitivity(self):
        result = score_pca_novelty(self.make_features(), components=2)
        self.assertEqual(result["method"], "PCA-based experimental signal-novelty ranking for researcher review.")
        self.assertEqual(len(result["scores"]), 51)
        self.assertTrue(all(np.isfinite(result["scores"])))
        self.assertEqual(result["ranked_trace_numbers"][0], 26)
        self.assertGreaterEqual(len(result["component_sensitivity"]), 2)

    def test_reproducible_scores(self):
        features = self.make_features()
        first = score_pca_novelty(features, components=2)
        second = score_pca_novelty(features, components=2)
        np.testing.assert_array_equal(first["scores"], second["scores"])
        self.assertEqual(first["ranked_trace_numbers"], second["ranked_trace_numbers"])

    def test_invalid_inputs_and_components(self):
        with self.assertRaises(ValueError):
            score_pca_novelty({"_feature_matrix": np.ones((3, 2))}, components=1)
        with self.assertRaises(ValueError):
            score_pca_novelty(self.make_features(), components=99)
        with self.assertRaises(ValueError):
            _pca_reconstruction_errors(np.ones((2, 2)), np.ones((1, 3)), 1)
        with self.assertRaises(ValueError):
            _pca_reconstruction_errors(np.ones((2, 2)), np.ones((1, 2)), 2)

class PcaApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_pca_api_response_and_configurable_components(self):
        response = self.client.get("/api/anomaly?profile=0&components=3")
        self.assertEqual(response.status_code, 200)
        pca = response.get_json()["pca_anomaly"]
        self.assertEqual(
            pca["method"],
            "PCA-based experimental signal-novelty ranking for researcher review.",
        )
        self.assertEqual(pca["selected_components"], 3)
        self.assertEqual(len(pca["scores"]), 51)
        self.assertIn("baseline_comparison", pca)

    def test_invalid_pca_components_return_400(self):
        self.assertEqual(
            self.client.get("/api/anomaly?profile=0&components=nope").status_code,
            400,
        )
        self.assertEqual(
            self.client.get("/api/anomaly?profile=0&components=0").status_code,
            400,
        )



class RobustBaselineRegressionTests(unittest.TestCase):
    def score_matrix(self, matrix):
        return score_profile_features(
            {
                "_feature_matrix": np.asarray(matrix, dtype=np.float64),
                "_feature_names": [f"feature_{i}" for i in range(np.asarray(matrix).shape[1])],
            },
            include_isolation_forest=False,
        )

    def test_constant_feature_does_not_change_scores_or_rankings(self):
        active = np.array([[1.0], [1.2], [0.9], [8.0], [1.1], [0.8], [1.0]])
        with_constant = np.column_stack([active, np.full(len(active), 123.0)])
        base_result = self.score_matrix(active)
        constant_result = self.score_matrix(with_constant)
        np.testing.assert_allclose(
            constant_result["baseline_scores"], base_result["baseline_scores"]
        )
        self.assertEqual(
            constant_result["baseline_ranked_trace_numbers"],
            base_result["baseline_ranked_trace_numbers"],
        )

    def test_nearly_constant_feature_uses_standard_deviation_floor(self):
        values = 100.0 + np.linspace(-5e-8, 5e-8, 51)
        values[-1] += 1e-3
        z, medians = _robust_z(values[:, None])
        standard_deviation = np.std(values)
        scale_floor = 0.05 * standard_deviation
        expected_deviation = abs(values[-1] - medians[0]) / scale_floor
        self.assertGreater(standard_deviation, 1e-6 * abs(medians[0]))
        self.assertAlmostEqual(abs(z[-1, 0]), expected_deviation)
        self.assertLess(abs(z[-1, 0]), 200.0)

    def test_existing_artificial_outlier_still_ranks_trace_four_first(self):
        values = np.array([[1.0], [1.1], [0.9], [10.0], [1.0], [0.95], [1.05]])
        result = self.score_matrix(values)
        self.assertEqual(result["baseline_ranked_trace_numbers"][0], 4)

    def test_all_constant_features_return_finite_zero_scores(self):
        result = self.score_matrix(np.full((7, 4), 3.5))
        self.assertTrue(np.isfinite(result["baseline_scores"]).all())
        self.assertEqual(result["baseline_scores"], [0.0] * 7)
        self.assertEqual(result["baseline_ranked_trace_numbers"], list(range(1, 8)))
