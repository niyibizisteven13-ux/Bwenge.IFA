"""Private inference service; use loopback/SSH or authenticated HTTPS."""
import hmac
import json
import os
import threading
from pathlib import Path
from flask import Flask, jsonify, request
import torch
from peft import PeftModel
from huggingface_hub import HfApi, snapshot_download
from common import SYSTEM, load_base, run_id

key = os.environ["IFA_WORKER_TOKEN"]
if len(key) < 32:
    raise RuntimeError("Worker token must be at least 32 characters")
repo = os.environ["IFA_HF_REPO"]
rid = run_id()
token = os.environ["HF_TOKEN"]
if os.environ.get("IFA_APPROVE_RUN") != rid:
    raise RuntimeError("Explicitly approve the evaluated run before serving")
if HfApi(token=token).repo_info(repo, repo_type="model").private is not True:
    raise RuntimeError("Model registry must be private")
revision = HfApi(token=token).repo_info(repo, repo_type="model").sha
snapshot = snapshot_download(repo, token=token, revision=revision,
    allow_patterns=[f"runs/{rid}/adapter/*", f"runs/{rid}/status.json"])
run_dir = Path(snapshot) / "runs" / rid
status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
if status.get("state") != "awaiting_review" or status.get("run") != rid:
    raise RuntimeError("Run has not completed training and evaluation")
adapter = run_dir / "adapter"
model, tokenizer, _ = load_base()
model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
model.eval()
model.config.use_cache = True
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 65536
lock = threading.Lock()

@app.before_request
def authenticate():
    if not hmac.compare_digest(request.headers.get("Authorization", ""), "Bearer " + key):
        return jsonify(error="unauthorized"), 401

@app.get("/health")
def health():
    return jsonify(status="ready", run=rid)

@app.post("/generate")
def generate():
    payload = request.get_json(silent=True) or {}
    prompt = payload.get("input")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16000:
        return jsonify(error="invalid input"), 400
    messages = [{"role":"system","content":SYSTEM},
                {"role":"user","content":prompt}]
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True).to(model.device)
    if inputs["input_ids"].shape[-1] > 4096:
        return jsonify(error="input too long"), 400
    if not lock.acquire(blocking=False):
        return jsonify(error="worker busy"), 429
    try:
        with torch.inference_mode():
            result = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                                    pad_token_id=tokenizer.pad_token_id)
        answer = tokenizer.decode(result[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        return jsonify(response=answer, run=rid)
    finally:
        lock.release()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("IFA_WORKER_PORT","5002")), threaded=True)
