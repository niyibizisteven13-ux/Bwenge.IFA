import base64,sys,unittest
from pathlib import Path
from unittest.mock import Mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from studio_voice_turn import run_turn
class VoiceTurnTests(unittest.TestCase):
    def test_voice_turn_uses_all_three_models_and_context(self):
        history=[{"user":"Hello","assistant":"Hi"}]
        evaluate=Mock(side_effect=[({"answer":"Muraho"},None),({"answer":"Muraho neza"},None),({},(16000,np.zeros(1600,dtype=np.float32)))])
        result=run_turn({"voice":"gasaro","audio":base64.b64encode(b"audio").decode(),"history":history},"asr.pt","text","tts.pt",evaluate)
        self.assertEqual(result["transcript"],"Muraho")
        self.assertEqual(result["reply"],"Muraho neza")
        self.assertTrue(base64.b64decode(result["audio_wav"]).startswith(b"RIFF"))
        self.assertEqual(evaluate.call_args_list[1].kwargs["history"],history)
        self.assertEqual(evaluate.call_args_list[2].kwargs["voice"],"gasaro")
    def test_no_fallback_when_synthesis_fails(self):
        evaluate=Mock(side_effect=[({"answer":"Muraho"},None),({"answer":"Muraho"},None),ValueError("TTS")])
        result=run_turn({"voice":"mugisha","audio":"YQ=="},"asr.pt","text","tts.pt",evaluate)
        self.assertNotIn("audio_wav",result)
        self.assertIn("voice_error",result)
    def test_empty_transcript_never_calls_language_model(self):
        evaluate=Mock(return_value=({"answer":""},None))
        with self.assertRaises(ValueError):
            run_turn({"voice":"mugisha","audio":"YQ=="},"asr.pt","text","tts.pt",evaluate)
        self.assertEqual(evaluate.call_count,1)
if __name__=="__main__":unittest.main()
