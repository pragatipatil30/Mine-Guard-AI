"""Tests for saved blocked-fold Isolation Forest reports."""
from __future__ import annotations

import csv
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import app
from experiment_reports import APPROVED_PROFILE_IDS, REPORT_DIR


class SavedExperimentApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_all_five_approved_profiles(self):
        for profile_id in APPROVED_PROFILE_IDS:
            with self.subTest(profile_id=profile_id):
                response = self.client.get(
                    "/api/experiment/isolation-forest",
                    query_string={"profile": profile_id},
                )
                self.assertEqual(response.status_code, 200)
                body = response.get_json()
                self.assertEqual(body["profile"]["profile_id"], profile_id)
                self.assertEqual(len(body["rankings"]), 51)
                self.assertEqual(len(body["method_comparisons"]), 3)
                self.assertEqual(len(body["seed_sensitivity"]), 4)
                self.assertEqual(body["experiment"]["random_seed"], 42)
                self.assertIn("not a mine detector", body["disclaimer"])

    def test_missing_and_invalid_profile_are_rejected(self):
        self.assertEqual(
            self.client.get("/api/experiment/isolation-forest").status_code, 400
        )
        response = self.client.get(
            "/api/experiment/isolation-forest",
            query_string={"profile": "unknown/profile"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"], "Unknown experiment profile ID.")

    def test_missing_report_directory_returns_503(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "no_reports"
            with patch("experiment_reports.REPORT_DIR", missing):
                response = self.client.get(
                    "/api/experiment/isolation-forest",
                    query_string={"profile": next(iter(APPROVED_PROFILE_IDS))},
                )
        self.assertEqual(response.status_code, 503)
        self.assertIn("run_summary.json", response.get_json()["error"])

    def _copy_reports(self, temp_dir):
        dest = Path(temp_dir)
        for name in (
            "run_summary.json",
            "per_profile_rankings.csv",
            "method_comparison.csv",
            "seed_sensitivity.csv",
        ):
            shutil.copyfile(REPORT_DIR / name, dest / name)
        return dest

    def test_malformed_summary_returns_503(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            report_dir = self._copy_reports(temp_dir)
            (report_dir / "run_summary.json").write_text("{bad json", encoding="utf-8")
            with patch("experiment_reports.REPORT_DIR", report_dir):
                response = self.client.get(
                    "/api/experiment/isolation-forest",
                    query_string={"profile": next(iter(APPROVED_PROFILE_IDS))},
                )
        self.assertEqual(response.status_code, 503)
        self.assertIn("valid JSON", response.get_json()["error"])

    def test_malformed_csv_returns_503(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            report_dir = self._copy_reports(temp_dir)
            (report_dir / "method_comparison.csv").write_text("not,a,valid,report\n", encoding="utf-8")
            with patch("experiment_reports.REPORT_DIR", report_dir):
                response = self.client.get(
                    "/api/experiment/isolation-forest",
                    query_string={"profile": next(iter(APPROVED_PROFILE_IDS))},
                )
        self.assertEqual(response.status_code, 503)
        self.assertIn("missing columns", response.get_json()["error"])

    def test_malformed_summary_structure_returns_503(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            report_dir = self._copy_reports(temp_dir)
            (report_dir / "run_summary.json").write_text(
                '{"status":"completed_with_isolation_forest","isolation_forest":[]}',
                encoding="utf-8",
            )
            with patch("experiment_reports.REPORT_DIR", report_dir):
                response = self.client.get(
                    "/api/experiment/isolation-forest",
                    query_string={"profile": next(iter(APPROVED_PROFILE_IDS))},
                )
        self.assertEqual(response.status_code, 503)
        self.assertIn("invalid", response.get_json()["error"])

    def test_incomplete_rankings_return_503(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            report_dir = self._copy_reports(temp_dir)
            path = report_dir / "per_profile_rankings.csv"
            with path.open("r", newline="", encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows[:-1])
            with patch("experiment_reports.REPORT_DIR", report_dir):
                response = self.client.get(
                    "/api/experiment/isolation-forest",
                    query_string={"profile": next(iter(APPROVED_PROFILE_IDS))},
                )
        self.assertEqual(response.status_code, 503)
        self.assertIn("255 rows", response.get_json()["error"])

    def test_existing_anomaly_route_still_serves_baseline_and_pca(self):
        response = self.client.get("/api/anomaly?profile=0")
        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertEqual(body["profile"]["id"], "0")
        self.assertIn("baseline_anomaly", body)
        self.assertIn("pca_anomaly", body)


if __name__ == "__main__":
    unittest.main()

