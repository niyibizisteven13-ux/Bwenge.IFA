"""One real microphone-to-reply turn using operator-selected IFA checkpoints.
Run on an authorized local/dedicated inference host, not a free Colab web server.
Input/output: one JSON document on stdin/stdout. No external AI fallback.
"""
import base64, binascii, io, json, os, sys, tempfile, time
from pathlib import Path
from studio_playground import evaluate

MAX_INPUT=3*1024*1024

def run_turn(req, asr, text, tts, evaluator=evaluate):
    if not isinstance(req,dict) or req.get("voice") not in ("mugisha","gasaro"):
        raise ValueError("Select Mugisha or Gasaro")
    raw=base64.b64decode(req["audio"],validate=True)
    if not 0<len(raw)<=MAX_INPUT:raise ValueError("Invalid recording size")
    history=req.get("history",[])
    if not isinstance(history,list) or len(history)>4:raise ValueError("Invalid history")
    for turn in history:
        if not isinstance(turn,dict) or any(not isinstance(turn.get(k),str) or len(turn[k])>500 for k in ("user","assistant")):
            raise ValueError("Invalid conversation turn")
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/"input.audio";p.write_bytes(raw)
        heard,_=evaluator("Speech recognition",asr,audio=str(p))
    transcript=heard["answer"].strip()
    if not transcript or not any(c.isalnum() for c in transcript):
        raise ValueError("IFA could not recognize speech. Please try again.")
    answer,_=evaluator("Text",text,question=transcript,history=history)
    reply=answer["answer"].strip()
    if not reply:raise ValueError("IFA language model returned an empty answer")
    result={"transcript":transcript,"reply":reply,"voice":req["voice"],"models":{"asr":str(Path(asr).name),"text":str(Path(text).name),"tts":str(Path(tts).name)}}
    spoken=reply[:250]
    if len(reply)>250 and " " in spoken:spoken=spoken.rsplit(" ",1)[0]
    try:
        _,sound=evaluator("Voice synthesis",tts,question=spoken,voice=req["voice"])
        if sound is None:raise ValueError("No audio")
        import soundfile as sf
        out=io.BytesIO();sf.write(out,sound[1],sound[0],format="WAV")
        result.update(audio_wav=base64.b64encode(out.getvalue()).decode(),spoken_text=spoken)
    except Exception:
        result["voice_error"]="IFA generated text but the selected voice checkpoint could not pronounce it."
    result["latency_ms"]=round((time.monotonic()-start)*1000)
    return result

def main():
    try:
        request=json.loads(sys.stdin.buffer.read(5*1024*1024+1))
        paths=[os.environ[k] for k in ("IFA_VOICE_ASR_CHECKPOINT","IFA_VOICE_TEXT_CHECKPOINT","IFA_VOICE_TTS_CHECKPOINT")]
        if not all(Path(p).is_absolute() and Path(p).exists() for p in paths):raise ValueError("Voice checkpoints unavailable")
        result=run_turn(request,*paths)
        print(json.dumps(result,ensure_ascii=False))
    except (ValueError,KeyError,binascii.Error):
        print(json.dumps({"error":"Voice turn could not be completed. Check the recording and configured model compatibility."}))
        sys.exit(2)
    except Exception:
        print(json.dumps({"error":"Voice inference failed."}))
        sys.exit(1)

if __name__=="__main__":main()
