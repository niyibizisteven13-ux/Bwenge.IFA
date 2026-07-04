import unittest

from scripts.inference_local import _extract_runway_months, build_fallback_response


class InferenceLocalTests(unittest.TestCase):
    def test_extract_runway_months_from_business_context(self):
        context = "Current Cash: $23200.00, Monthly Spend: $3000.00. Runway is 7.7 months."
        self.assertEqual(_extract_runway_months(context), 7.7)

    def test_build_fallback_response_is_defensive_for_short_runway(self):
        response = build_fallback_response(
            "What is the market outlook for BTC?",
            "Current Cash: $23200.00, Monthly Spend: $3000.00. Runway is 7.7 months.",
            "Local sync 2026-05-21: BTC is at $82,400, ETH is at $2,450, RSI is 62, and BTC is above the 200-day EMA at $72,500.",
        )
        self.assertIn("Do not chase new BTC exposure right now", response)
        self.assertIn("high-sensitivity risk tier", response)
        self.assertIn("Prioritize defense", response)


if __name__ == "__main__":
    unittest.main()
