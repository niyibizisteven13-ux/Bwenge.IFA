"""Consented Kinyarwanda voice collection and native speech-recognition training."""
import os, sys, json, uuid, math, secrets, threading, subprocess, time, re
from pathlib import Path
import gradio as gr
import soundfile as sf
import numpy as np
from scipy.signal import resample_poly
ROOT=Path(os.environ.get("IFA_STUDIO_ROOT","models/ifa_studio")).resolve()/"voice_rw"
ROOT.mkdir(parents=True,exist_ok=True)
(ROOT/"audio").mkdir(exist_ok=True)
lock=threading.Lock()
prompts=["Muraho, amakuru yawe?","Uyu munsi ni umunsi mwiza.","Niga ku ishuri.","U Rwanda ni igihugu cy'imisozi igihumbi.","Ndashaka kumenya uko ikoranabuhanga rikora.","Ubuhinzi bufite akamaro mu bukungu.","Amazi meza ni ingenzi ku buzima.","Twubake igihugu cyacu dufatanyije."]
def save(audio,text,speaker,consent):
    if not consent:return "Consent is required. Only upload your own voice or authorized recordings."
    if not re.fullmatch(r"[A-Za-z0-9_-]{3,40}",speaker.strip()):return "Use a stable anonymous speaker code, not a real name."
    text=text.strip()
    if not text or len(text)>500 or audio is None:return "Record audio and provide its exact transcript (1–500 characters)."
    if not lock.acquire(blocking=False):return "A training job is running; save after it finishes."
    try:
        sr,x=audio
        x=np.asarray(x)
        if x.ndim==2:x=x.astype(np.float32).mean(axis=1)
        elif x.ndim!=1:return "Unsupported audio shape."
        if np.issubdtype(np.asarray(audio[1]).dtype,np.integer):x=x.astype(np.float32)/max(abs(np.iinfo(np.asarray(audio[1]).dtype).min),np.iinfo(np.asarray(audio[1]).dtype).max)
        else:x=x.astype(np.float32)
        if not np.isfinite(x).all() or sr<=0:return "Invalid audio."
        duration=len(x)/sr
        if not 1<=duration<=25:return "Record a clip between 1 and 25 seconds."
        if np.max(np.abs(x))<.005:return "Recording is too quiet."
        if len(text)>duration*30:return "Transcript seems too long for this recording."
        divisor=math.gcd(sr,16000);x=resample_poly(x,16000//divisor,sr//divisor)
        name="audio/"+uuid.uuid4().hex+".wav";sf.write(ROOT/name,np.clip(x,-1,1),16000,subtype="PCM_16")
        row={"audio":name,"text":text,"speaker":speaker.strip(),"consent":True,"language":"rw","seconds":len(x)/16000,"use":"speech-model training"}
        with (ROOT/"manifest.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(row,ensure_ascii=False)+"\n");f.flush()
        return "Saved: "+name+" — "+str(round(row["seconds"],1))+" seconds"
    finally:lock.release()
def train(epochs):
    if not lock.acquire(blocking=False):
        yield "Another job is running.";return
    proc=None
    try:
        out=ROOT/"runs"/uuid.uuid4().hex[:12];out.mkdir(parents=True)
        log=out/"training.log"
        with log.open("w") as f:
            proc=subprocess.Popen([sys.executable,"-u",str(Path(__file__).with_name("kinyarwanda_asr_train.py")),"--root",str(ROOT),"--out",str(out),"--epochs",str(int(epochs))],stdout=f,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                yield log.read_text(errors="replace")[-10000:] or "Preparing speech data..."
                time.sleep(2)
        yield log.read_text(errors="replace")[-10000:]+f"\nExit code {proc.returncode}\nRun: {out}"
    finally:
        if proc is not None and proc.poll() is None:proc.terminate();proc.wait()
        lock.release()
with gr.Blocks(title="IFA Voice Studio") as demo:
    gr.Markdown("# IFA Voice Studio — Kinyarwanda\nRecord consented audio, provide accurate transcripts, and train a native speech recognition prototype. This does not yet synthesize speech.")
    speaker=gr.Textbox(label="Anonymous speaker code")
    prompt=gr.Dropdown(prompts,label="Practice sentence",allow_custom_value=True)
    text=gr.Textbox(label="Exact spoken transcript")
    prompt.change(lambda s:s,inputs=prompt,outputs=text)
    audio=gr.Audio(sources=["microphone","upload"],type="numpy",label="Record or upload your voice")
    consent=gr.Checkbox(label="I authorize this recording for speech model training and have permission from its speaker.")
    save_button=gr.Button("Save training recording",variant="primary")
    msg=gr.Textbox(label="Recording status",interactive=False)
    save_button.click(save,[audio,text,speaker,consent],msg)
    gr.Markdown("Train requires at least 30 clips from 3 distinct consenting speakers. This is a smoke test, not a quality target.")
    epochs=gr.Slider(1,100,value=10,step=1,label="Training epochs")
    go=gr.Button("Train speech recognition")
    logs=gr.Textbox(label="Training logs and measured CER/WER",lines=12,interactive=False)
    go.click(train,epochs,logs)
if __name__=="__main__":
    share=os.environ.get("IFA_STUDIO_SHARE")=="1"
    auth=("ifa",os.environ.get("IFA_STUDIO_PASSWORD") or secrets.token_urlsafe(18))
    if share:print("Voice Studio login:",*auth,flush=True)
    demo.queue().launch(share=share,auth=auth if share else None)
