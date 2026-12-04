"""Local/Colab visual training controller for the native IFA baseline."""
import os, sys, subprocess, threading, time, secrets, json
from pathlib import Path
import gradio as gr
from studio_playground import build as build_playground
ROOT=Path(os.environ.get("IFA_STUDIO_ROOT","models/ifa_studio")).resolve()
ROOT.mkdir(parents=True,exist_ok=True)
SCRIPT=Path(__file__).resolve().with_name("native_curriculum_baseline.py")
lock=threading.Lock()
process=None
def status():
    import torch
    return ("GPU: "+torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
def start(source, pretrain, sft):
    global process
    if not lock.acquire(blocking=False):
        yield "A training job is already running.", None, None
        return
    try:
        run=ROOT/time.strftime("%Y%m%d-%H%M%S")
        run=run.with_name(run.name+"-"+secrets.token_hex(3))
        run.mkdir()
        cmd=[sys.executable,"-u",str(SCRIPT),"--pretrain",str(int(pretrain)),"--sft",str(int(sft)),"--out",str(run)]
        if source:
            cmd += ["--resume",str(source)]
        logs=run/"training.log"
        with logs.open("w",encoding="utf-8") as f:
            process=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
            while process.poll() is None:
                yield logs.read_text(errors="replace")[-12000:],None,None
                time.sleep(1)
            code=process.returncode
        ckpt=run/"checkpoint.pt"
        metrics=run/"metrics.json"
        yield logs.read_text(errors="replace")[-12000:]+f"\nExit code: {code}",str(ckpt) if ckpt.exists() else None, json.loads(metrics.read_text()) if metrics.exists() else None
    finally:
        process=None
        lock.release()
def stop():
    if process is not None and process.poll() is None:
        process.terminate()
        return "Stop requested. Last completed checkpoint is retained."
    return "No running job."
def collect_data(wiki, books, confirmed):
    global process
    if books and not confirmed:
        yield "Confirm that book rights have been reviewed before collection."
        return
    if not lock.acquire(blocking=False):
        yield "Another Studio job is running."
        return
    try:
        vault=ROOT/"dataset_vault"
        vault.mkdir(exist_ok=True)
        logs=vault/"collection.log"
        cmd=[sys.executable,"-u",str(SCRIPT.with_name("native_dataset_collector.py")),"--root",str(vault),"--wiki",str(int(wiki)),"--books",str(int(books))]
        if confirmed: cmd.append("--confirm-book-rights")
        with logs.open("w",encoding="utf-8") as f:
            process=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
            while process.poll() is None:
                yield logs.read_text(errors="replace")[-12000:] or "Preparing data sources..."
                time.sleep(2)
            code=process.returncode
        yield logs.read_text(errors="replace")[-12000:]+f"\nExit code: {code}"
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait()
        process=None
        lock.release()
with gr.Blocks(title="IFA Training Studio") as demo:
    gr.Markdown("# IFA Training Studio\nNative neural network training • English / Kinyarwanda / French\nThis version runs the existing arithmetic baseline, not a general language model.")
    gr.Textbox(value=status(),label="Compute device",interactive=False)
    with gr.Row():
        with gr.Column():
            source=gr.File(label="Resume trusted IFA baseline checkpoint (.pt)",file_types=[".pt"],type="filepath")
            pre=gr.Slider(0,1000,value=120,step=1,label="Total pretraining steps")
            sft=gr.Slider(0,10000,value=2000,step=1,label="Total supervised steps")
            gr.Markdown("For resumed checkpoints, enter cumulative step targets, not additional steps. Keep pretraining at 120 when resuming the original supervised model.")
            go=gr.Button("Start training",variant="primary")
            halt=gr.Button("Stop training")
            state=gr.Textbox(label="Control status",interactive=False)
        with gr.Column():
            log=gr.Textbox(label="Live training output",lines=20,interactive=False)
            checkpoint=gr.File(label="Download saved checkpoint")
            metrics=gr.JSON(label="Measured evaluation")
    with gr.Accordion("Dataset Studio — automatic books and articles",open=True):
        gr.Markdown("Collection targets are cumulative. Completed documents are retained and duplicate content is skipped. Every successful collection creates a separate snapshot and tokenizer. Requires datasets, huggingface_hub and tokenizers.")
        wiki=gr.Slider(100,100000,value=5000,step=100,label="Wikipedia articles per language")
        books=gr.Slider(0,10000,value=0,step=100,label="English public-domain book target")
        rights=gr.Checkbox(label="I have reviewed the book source and local reuse rights")
        collect=gr.Button("Collect and prepare dataset",variant="primary")
        collection_log=gr.Textbox(label="Collection progress and snapshot path",lines=12,interactive=False)
        collect.click(collect_data,[wiki,books,rights],collection_log)
    if os.environ.get("IFA_STUDIO_SHARE")!="1":
        with gr.Accordion("IFA Playground • models, datasets & evaluation",open=True):
            build_playground(ROOT,lock)
    else:
        gr.Markdown("Playground uses local model paths and is disabled in public-share mode.")
    go.click(start,[source,pre,sft],[log,checkpoint,metrics])
    halt.click(stop,outputs=state,queue=False)
if __name__=="__main__":
    share=os.environ.get("IFA_STUDIO_SHARE")=="1"
    auth=("ifa",os.environ.get("IFA_STUDIO_PASSWORD") or secrets.token_urlsafe(18))
    if share: print("Studio login:",auth[0],auth[1],flush=True)
    demo.queue().launch(share=share,auth=auth if share else None)
