import sys, unittest, tempfile, json, uuid
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from studio_playground import score, train_command
from studio_test_request import run

class PlaygroundTests(unittest.TestCase):
    def test_exact_and_word_error(self):
        self.assertEqual(score("Text"," Muraho ","muraho"),{"exact_match":1})
        self.assertEqual(score("Speech recognition","muraho","muraho neza")["wer"],.5)
        self.assertIsNone(score("Voice synthesis","not scored","anything"))
    def test_comparison_uses_both_exact_checkpoints(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=root/"old.pt";new=root/"new.pt";old.write_bytes(b"old");new.write_bytes(b"new")
            req={"schema":1,"id":str(uuid.uuid4()),"mode":"Text","baseline":str(old),"candidate":str(new),"question":"2+2","expected":"4"}
            with patch("studio_test_request.evaluate",side_effect=[({"answer":"3"},None),({"answer":"4"},None)]) as e:
                report=run(req,root)
            self.assertEqual(e.call_count,2)
            self.assertEqual(report["results"][0]["score"]["exact_match"],0)
            self.assertEqual(report["results"][1]["score"]["exact_match"],1)
            self.assertNotEqual(report["results"][0]["weight_sha256"],report["results"][1]["weight_sha256"])
    def test_outside_root_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            req={"schema":1,"id":str(uuid.uuid4()),"mode":"Text","candidate":__file__,"question":"test"}
            self.assertEqual(run(req,d)["results"][0]["status"],"error")
    def test_resume_scope(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):train_command("tts",d,Path(d)/"out",10,d)

if __name__=="__main__":unittest.main()
