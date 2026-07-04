import json
import tempfile
import unittest
from pathlib import Path

from action import logger


class LoggerTests(unittest.TestCase):
    def test_log_decision_appends_jsonl_record(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "decision_log.jsonl"
            original_log_file = logger.LOG_FILE
            logger.LOG_FILE = log_path
            try:
                logger.log_decision(
                    user_input="What should I do?",
                    brain_output="Hold cash",
                    context={"business_context": "test"},
                )
            finally:
                logger.LOG_FILE = original_log_file

            self.assertTrue(log_path.exists())
            records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["user_input"], "What should I do?")
            self.assertEqual(records[0]["brain_output"], "Hold cash")
            self.assertEqual(records[0]["context"]["business_context"], "test")
            self.assertIn("timestamp", records[0])


if __name__ == "__main__":
    unittest.main()
