"""Local-only model playground: actual checkpoints, no provider fallback."""
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
MODES = ("Text", "Speech recognition", "Image classification", "Voice synthesis")
def checkpoint(path):
    p = Path(str(path)).expanduser().resolve()
    if not str(path).strip() or not p.exists():
        raise ValueError("Select an existing, trusted local checkpoint.")
    return p

def evaluate(mode, path, question="", audio=None, image=None, voice="mugisha", history=None):
    import torch
    p = checkpoint(path)
    t = time.monotonic()
    meta = {"checkpoint": p.name, "mode": mode, "device": "cpu"}
    if mode == "Text":
        if not question.strip() or len(question) > 4000:
            raise ValueError("Enter a question of 1–4000 characters.")
        if p.is_file():
            from native_curriculum_baseline import IFA, enc, prompt
            model = IFA()
            model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)["model"])
            model.eval()
            ids = [0] + enc(prompt(question))
            if len(ids) > 59:
                raise ValueError("Arithmetic baseline supports only short prompts.")
            output = []
            with torch.inference_mode():
                for _ in range(min(5,64-len(ids))):
                    k = int(model(torch.tensor([ids[-64:]]) )[0, -1].argmax())
                    if k == 1: break
                    if k >= 3 and k < 259: output.append(k-3)
                    ids.append(k)
            answer = bytes(output).decode("utf-8", errors="replace")
        else:
            from tokenizers import Tokenizer
            from transformers import GPT2LMHeadModel
            if (p/"final"/"config.json").exists(): p = p/"final"
            tokfile = p/"tokenizer.json"
            if not tokfile.exists(): tokfile = p.parent/"tokenizer.json"
            tok = Tokenizer.from_file(str(tokfile))
            model = GPT2LMHeadModel.from_pretrained(str(p), local_files_only=True, use_safetensors=True).eval()
            if model.config.vocab_size != tok.get_vocab_size():
                raise ValueError("Tokenizer and model vocabulary differ.")
            context = "".join("User: "+turn["user"]+"\nAssistant: "+turn["assistant"]+"\n" for turn in (history or [])[-4:])
            ids = tok.encode(context+"User: "+question+"\nAssistant: ").ids
            n = model.config.n_positions
            limit = min(64, n//2)
            ids = ids[-(n-limit):]
            with torch.inference_mode():
                out = model.generate(torch.tensor([ids]), max_new_tokens=limit,
                    do_sample=False, pad_token_id=model.config.eos_token_id)
            answer = tok.decode(out[0,len(ids):].tolist())
        meta["answer"] = answer
    elif mode == "Speech recognition":
        if not audio: raise ValueError("Record or upload audio first.")
        import tempfile
        from kinyarwanda_asr_train import ASR, features
        data = torch.load(p, map_location="cpu", weights_only=True)
        vocab = data["vocab"]
        model = ASR(len(vocab)+2)
        model.load_state_dict(data["model"]); model.eval()
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d)/"sample.wav"
            subprocess.run(["ffmpeg","-nostdin","-v","error","-i",str(audio),"-t","25","-ar","16000","-ac","1",str(wav)],check=True,timeout=30)
            x=features(wav)
        with torch.inference_mode():
            ids=model(x[None],torch.tensor([len(x)])).argmax(-1).flatten().tolist()
        inverse={v:k for k,v in vocab.items()}; previous=-1; out=[]
        for k in ids:
            if k and k!=previous: out.append(inverse.get(k,"�"))
            previous=k
        meta["answer"]="".join(out)
    elif mode == "Image classification":
        if image is None: raise ValueError("Upload an image first.")
        from PIL import Image
        import numpy as np
        from torch import nn
        data=torch.load(p,map_location="cpu",weights_only=True); labels=data["labels"]
        model=nn.Sequential(nn.Conv2d(3,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(64,128,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((1,1)),nn.Flatten(),nn.Linear(128,len(labels)))
        model.load_state_dict(data["model"]);model.eval()
        with Image.open(image) as im:
            if im.width*im.height>16000000: raise ValueError("Image too large.")
            x=np.asarray(im.convert("RGB").resize((96,96)),dtype=np.float32)/255
        with torch.inference_mode():
            probs=model(torch.from_numpy(x).permute(2,0,1)[None]).softmax(-1)[0]
        inv={v:k for k,v in labels.items()}
        meta["predictions"]=[{"label":inv[int(i)],"score":float(probs[i])} for i in probs.argsort(descending=True)[:5]]
        meta["answer"]=meta["predictions"][0]["label"]
        meta["scope"]="Known-label classification only, not open-ended image question answering."
    elif mode == "Voice synthesis":
        from studio_voice_baseline import synthesize
        result=synthesize(p,question,voice)
        meta["answer"]="Experimental synthesis; listen and assess pronunciation."
        meta["latency_ms"]=round((time.monotonic()-t)*1000)
        return meta,result
    else:
        raise ValueError("Unknown modality")
    meta["latency_ms"]=round((time.monotonic()-t)*1000)
    return meta,None

def score(mode, answer, expected):
    if not expected.strip() or mode=="Voice synthesis": return None
    if mode=="Speech recognition":
        from kinyarwanda_asr_train import edit,norm
        ref=norm(expected); hyp=norm(answer)
        return {"cer":edit(ref,hyp)/max(1,len(ref)),"wer":edit(ref.split(),hyp.split())/max(1,len(ref.split()))}
    return {"exact_match":int(answer.strip().casefold()==expected.strip().casefold())}

def compare(mode, baseline, candidate, question, audio, image, voice, expected, root):
    results=[]; sounds=[]
    if not candidate.strip(): raise gr.Error("Enter the candidate checkpoint path.")
    for role,path in (("baseline",baseline),("candidate",candidate)):
        if not path.strip(): results.append({"role":role,"status":"not selected"});sounds.append(None);continue
        try:
            result,sound=evaluate(mode,path,question,audio,image,voice)
            result.update(role=role,status="ok",score=score(mode,result["answer"],expected))
            results.append(result);sounds.append(sound)
        except Exception as e:
            results.append({"role":role,"status":"error","error":str(e)[:500]});sounds.append(None)
    # Persist measured scores, not private prompts, audio or answers.
    log=Path(root)/"playground";log.mkdir(parents=True,exist_ok=True)
    record={"id":uuid.uuid4().hex,"timestamp":time.time(),"mode":mode,"results":[{k:v for k,v in r.items() if k in ("role","checkpoint","status","score","latency_ms")} for r in results]}
    (log/(record["id"]+".json")).write_text(json.dumps(record,indent=2))
    return results[0],results[1],sounds[0],sounds[1]

def history(root):
    folder=Path(root)/"playground"
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"),key=lambda p:p.stat().st_mtime,reverse=True)[:50]]

def import_bundle(file,kind,rights,root):
    if not file or not rights: raise gr.Error("Upload a dataset JSON and confirm its license and permissions.")
    out=Path(root)/"imports"/uuid.uuid4().hex
    result=subprocess.run([sys.executable,str(HERE/"studio_dataset_import.py"),"--bundle",str(file),"--kind",kind,"--out",str(out)],capture_output=True,text=True,timeout=300)
    if result.returncode: raise gr.Error(result.stderr[-1200:] or "Dataset validation failed")
    return str(out),result.stdout

def train_command(recipe,source,out,steps,resume=""):
    if not str(source).strip(): raise ValueError("Choose a prepared dataset folder.")
    if not 1<=steps<=3000: raise ValueError("Invalid training steps")
    src=checkpoint(source)
    if recipe=="text":
        if resume.strip():
            return [sys.executable,"-u",str(HERE/"continue_exported_model.py"),"--model",str(checkpoint(resume)),"--data",str(src/"rw.jsonl"),"--out",str(out),"--additional-steps",str(steps)]
        return [sys.executable,"-u",str(HERE/"native_scale_pretrain.py"),"--data",str(src),"--languages","rw","--profile","5m","--out",str(out),"--steps",str(steps)]
    names={"speech":"kinyarwanda_asr_train.py","vision":"studio_vision_train.py","tts":"studio_voice_baseline.py"}
    if resume.strip(): raise ValueError("Resume is currently supported only for exported text models.")
    return [sys.executable,"-u",str(HERE/names[recipe]),"--root",str(src),"--out",str(out),"--epochs",str(min(50,steps))]

def run_training(recipe,source,steps,resume,root,lock):
    if not lock.acquire(blocking=False): raise gr.Error("Another Studio job is running.")
    proc=None
    try:
        out=Path(root)/"runs"/(recipe+"-"+uuid.uuid4().hex[:12]);out.mkdir(parents=True)
        cmd=train_command(recipe,source,out,int(steps),resume)
        # Text continuation creates its own output directory.
        if recipe=="text" and resume.strip():out.rmdir()
        logfile=Path(root)/"runs"/(out.name+".log")
        with logfile.open("w") as f:
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                yield logfile.read_text(errors="replace")[-12000:],None
                time.sleep(1)
        metrics=out/"metrics.json"
        yield logfile.read_text(errors="replace")[-12000:]+"\nExit: "+str(proc.returncode)+"\nRun: "+str(out),json.loads(metrics.read_text()) if metrics.exists() else None
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate();proc.wait()
        lock.release()

def colab_link():
    return "https://colab.research.google.com/github/niyibizisteven13-ux/Bwenge.IFA/blob/main/notebooks/IFA_Multimodal_Training.ipynb"

def build(root,lock):
    gr.Markdown("## Model playground & evaluation\nActual local weights only. Compare the same test input against a baseline and candidate. No external AI fallback. Image models currently classify known labels; the TTS baseline is experimental.")
    with gr.Tabs():
        with gr.Tab("Playground"):
            mode=gr.Radio(list(MODES),value="Text",label="Test mode")
            with gr.Row():
                baseline=gr.Textbox(label="Baseline checkpoint path (optional)")
                candidate=gr.Textbox(label="Candidate checkpoint path")
            question=gr.Textbox(label="Question or text to speak",lines=3)
            with gr.Row():
                audio=gr.Audio(sources=["microphone","upload"],type="filepath",label="Speech input")
                image=gr.Image(type="filepath",label="Image input")
            voice=gr.Radio(["mugisha","gasaro"],value="mugisha",label="Synthesis voice")
            expected=gr.Textbox(label="Expected transcript, class or exact answer (optional)")
            test=gr.Button("Run actual model comparison",variant="primary")
            with gr.Row():
                a=gr.JSON(label="Baseline result");b=gr.JSON(label="Candidate result")
            with gr.Row():
                av=gr.Audio(label="Baseline voice");bv=gr.Audio(label="Candidate voice")
            def run_compare(m,a,b,q,x,y,v,e): return compare(m,a,b,q,x,y,v,e,root)
            test.click(run_compare,[mode,baseline,candidate,question,audio,image,voice,expected],[a,b,av,bv])
            gr.Markdown("Exact-match is a narrow text check, not a general intelligence score. Compare voice pronunciation by listening. Use held-out inputs not used for training.")
        with gr.Tab("Evaluation history"):
            refresh=gr.Button("Load measured test history")
            hist=gr.JSON(label="Latest 50 comparisons")
            refresh.click(lambda:history(root),outputs=hist)
        with gr.Tab("Dataset & training"):
            gr.Markdown("Import an authorized Studio JSON bundle or use a local prepared dataset folder. For large public datasets, prepare data in Drive/Colab; never put private media in Git.")
            file=gr.File(type="filepath",file_types=[".json"],label="Dataset JSON bundle")
            kind=gr.Radio(["text","speech","vision"],value="text",label="Dataset type")
            rights=gr.Checkbox(label="I have reviewed source license, privacy and applicable speaker permissions")
            imp=gr.Button("Validate and import")
            src=gr.Textbox(label="Prepared dataset folder")
            ilog=gr.Textbox(label="Import result")
            imp.click(lambda f,k,r:import_bundle(f,k,r,root),[file,kind,rights],[src,ilog])
            recipe=gr.Radio(["text","speech","vision","tts"],value="text",label="Training recipe")
            steps=gr.Number(value=10,minimum=1,maximum=3000,precision=0,label="Text steps / other modality epochs (maximum 50)")
            resume=gr.Textbox(label="Prior exported text model folder (optional)")
            go=gr.Button("Train locally",variant="primary")
            log=gr.Textbox(lines=12,label="Actual training log")
            metrics=gr.JSON(label="Measured training metrics")
            def stream(r,s,n,p): yield from run_training(r,s,n,p,root,lock)
            go.click(stream,[recipe,src,steps,resume],[log,metrics])
            gr.Markdown("[Open multimodal training notebook in Google Colab]("+colab_link()+")")
