import json
import math
import sqlite3
from contextlib import closing
import tempfile
import unittest
from pathlib import Path

from app import create_app


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app()
        cls.client = cls.app.test_client()
        cls.text = "I am upset about an unauthorized charge on my credit card."
        cls.result = cls.client.post("/predict", json={"text": cls.text}).json

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.db = Path(directory.name) / "feedback.sqlite3"
        self.app.config["FEEDBACK_DB"] = self.db
        self.payload = dict(text=self.text, predicted=self.result["product"],
                            model_id=self.result["model_id"], correction="Mortgage")

    def test_explanation_reconstructs_log_ratio(self):
        for text in (self.text, "mortgage", "credit card payment credit card payment"):
            result = self.client.post("/predict", json={"text": text}).json
            explanation = result["explanation"]
            total = sum(t["effect"] for t in explanation["terms"])
            total += explanation["other_terms"] + explanation["intercept"]
            expected = math.log(result["model_score"] / result["routing_check"]["runner_up_score"])
            self.assertAlmostEqual(total, expected, places=5)
            self.assertTrue(explanation["terms"])

    def test_private_correction_then_opt_in_and_revoke(self):
        for consent in (False, True, False):
            payload = dict(self.payload)
            if consent:
                payload.update(save_vector=True, correction="Student loan")
            response = self.client.post("/feedback", json=payload)
            self.assertEqual(response.status_code, 200)
            with closing(sqlite3.connect(self.db)) as db:
                rows = db.execute("SELECT corrected, vector_json FROM corrections").fetchall()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0], payload["correction"])
            if consent:
                vector = json.loads(rows[0][1])
                self.assertAlmostEqual(sum(v*v for v in vector.values()), 1, places=5)
            else:
                self.assertIsNone(rows[0][1])
            self.assertNotIn(self.text.encode(), self.db.read_bytes())

    def test_invalid_feedback(self):
        for change, code in [({"correction": self.result["product"]},422),
                              ({"correction":"Unknown"},422), ({"text":""},422),
                              ({"model_id":"old"},409), ({"predicted":"Mortgage"},409),
                              ({"save_vector":"true"},422)]:
            r = self.client.post("/feedback", json=self.payload | change)
            self.assertEqual(r.status_code, code)
        self.assertFalse(self.db.exists())
