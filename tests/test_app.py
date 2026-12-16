import unittest
from app import create_app


class ApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = create_app().test_client()

    def test_home_and_assets(self):
        for url in ("/", "/static/workspace.css", "/static/workspace.js"):
            with self.client.get(url) as r:
                self.assertEqual(r.status_code, 200)

    def test_health(self):
        self.assertEqual(self.client.get("/health").json["products"], 9)

    def test_analysis_panel_includes_both_review_signals(self):
        page = self.client.get("/").get_data(as_text=True)
        results = page.split('id="output"', 1)[1].split("</main>", 1)[0]
        for signal in ("sentiment", "urgency"):
            with self.subTest(signal=signal):
                self.assertIn(f'id="{signal}-title">{signal.title()}</h3>', results)
                self.assertIn(f'id="{signal}-evidence"', results)

    def test_routing(self):
        response = self.client.post(
            "/predict",
            json={
                "text": "I am frustrated by an unauthorized charge on my Visa credit card yesterday."
            },
        )
        self.assertEqual(response.status_code, 200)
        d = response.json
        self.assertEqual(d["product"], "Credit card or prepaid card")
        self.assertLessEqual(d["model_score"], 1)
        self.assertGreater(d["model_score"], 0)
        check = d["routing_check"]
        self.assertNotEqual(check["runner_up"], d["product"])
        self.assertGreaterEqual(check["runner_up_score"], 0)
        self.assertAlmostEqual(check["margin"], d["model_score"] - check["runner_up_score"])
        self.assertLessEqual(check["margin_low"], check["margin"])
        self.assertGreater(check["margin_high"], check["margin"])
        self.assertEqual((check["reference_correct"], check["reference_total"]), (1564, 1963))
        self.assertIn("unauthorized charge", d["urgency_matches"])
        self.assertLess(d["sentiment_score"], 0)
        self.assertIn("credit card", d["key_phrases"])
        self.assertTrue(d["entities"])
        for e in d["entities"]:
            self.assertEqual(d["clean_text"][e["start"] : e["end"]], e["text"])

    def test_invalid_inputs(self):
        for body in (
            {},
            [],
            {"text": 4},
            {"text": "   "},
            {"text": "!!!"},
            {"text": "\ud800"},
            {"text": "qqqxzzz"},
            {"text": "a" * 50001},
        ):
            with self.subTest(body_type=type(body).__name__):
                self.assertEqual(
                    self.client.post("/predict", json=body).status_code, 422
                )

    def test_content_type(self):
        self.assertEqual(self.client.post("/predict", data="test").status_code, 415)
        self.assertEqual(
            self.client.post(
                "/predict", data="{", content_type="application/json"
            ).status_code,
            422,
        )

    def test_request_limit(self):
        self.assertEqual(
            self.client.post("/predict", json={"text": "a" * 260000}).status_code, 413
        )

    def test_mask_and_no_cue(self):
        d = self.client.post(
            "/predict",
            json={
                "text": "XXXX contact me at test@example.com about mortgage payments."
            },
        ).json
        self.assertNotIn("@", d["clean_text"])
        self.assertNotIn("XXXX", d["clean_text"])
        self.assertEqual(d["urgency_matches"], [])
        self.assertEqual(d["sentiment_matches"], [])


if __name__ == "__main__":
    unittest.main()
