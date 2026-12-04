# IFA private foundation pilot

This is an opt-in pilot for Qwen/Qwen2.5-1.5B-Instruct (Apache-2.0). The existing IFA brain and legacy chat are preserved; the private Studio chat uses curated markdown from ifa_brain and never falls back to external inference providers. No automatic training on conversations. Do not use the production VPS for weights.

## 1. Private data and registry
Create a private Hugging Face model repository, e.g. YOUR_USER/IFA-1.5B-private. Generate a scoped write token for the GPU and a read token for the Codespace. Never commit either. Review the training data license and consent; keep student scripts, chats, external model outputs and confidential information out unless rights and applicable permissions explicitly allow the use. Provide separate train and eval JSONL files in private storage; each row has question, answer, language (en/rw/fr), source, rights, and approved (true only after human review). Both splits must contain all three languages and no duplicate questions. Validation checks metadata, not the truth of the approval. For example, schema only (not a training example):

    {"question":"...","answer":"...","language":"rw","source":"reviewed source","rights":"license or permission","approved":false}

Start with a reviewed pilot; aim for 200–300 independently reviewed evaluation questions before claiming quality. Held-out loss by language is not a substitute for human factual/fluency evaluation.

## 2. Colab GPU training
Open notebooks/ifa_private_foundation.ipynb in Colab, or use the cells below. Set runtime to GPU (T4 if available). Add HF_TOKEN and IFA_HF_REPO to Colab Secrets. Mount a private Drive folder containing the two reviewed JSONL files. Run these cells in order:

    !nvidia-smi
    !git clone -b feature/ifa-private-foundation https://github.com/niyibizisteven13-ux/Bwenge.IFA.git
    %cd /content/Bwenge.IFA
    !pip install -r foundation/requirements.txt

If Colab requests a restart, restart then change back to the repository directory. Use CUDA-enabled PyTorch supplied by Colab.

    import os
    from google.colab import userdata, drive
    drive.mount("/content/drive")
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    os.environ["IFA_HF_REPO"] = userdata.get("IFA_HF_REPO")
    os.environ["IFA_RUN_ID"] = "mini-001"

    !python foundation/train.py --train /content/drive/MyDrive/IFA/train.jsonl --eval /content/drive/MyDrive/IFA/eval.jsonl --out /content/drive/MyDrive/IFA/mini-001 --steps 50

The trainer quantizes the public base directly on the GPU. It writes real metrics to a private model registry and saves Trainer checkpoints to the provided persistent directory every 25 steps. If interrupted, resume with the same data and run ID, adding --resume /content/drive/MyDrive/IFA/mini-001/checkpoints/checkpoint-25 (replace with existing checkpoint). A final adapter is uploaded only on successful training. Use a distinct run ID for every independent experiment. Do not reuse a run ID for different data. Free GPU availability and successful execution are not guaranteed. The BF16 base download can use ~3.1 GB of transient disk. No model weights go to Codespaces.

## 3. Codespace Studio
Use the feature branch, run npm ci, then create .env.local or .env (server loads .env by default; use .env here). Set IFA_FOUNDATION_ENABLED=1, IFA_STUDIO_TOKEN to a random 32+ character secret (openssl rand -hex 32), IFA_HF_REPO, IFA_RUN_ID and a read-scoped HF_TOKEN. Keep port 3000 private. Run npm run dev; open IFA Local Training Lab, enter the Studio token. Status is pulled from the private registry every 30 seconds; no public webhook is needed. Old simulated training endpoints return 410. Never share the legacy app publicly while using private data.

## 4. Inference after manual evaluation
On a Linux GPU host with CUDA PyTorch and the requirements installed, set HF_TOKEN (read scoped), IFA_HF_REPO, IFA_RUN_ID, IFA_APPROVE_RUN (exact run ID only after reviewing quality), and IFA_WORKER_TOKEN (a different random 32+ character secret). Run:

    python foundation/serve.py

The worker binds to loopback port 5002. Connect the Codespace to the GPU host via a private SSH tunnel (if SSH access is available):

    ssh -N -L 5002:127.0.0.1:5002 USER@GPU_HOST

In Codespace .env set IFA_WORKER_URL=http://127.0.0.1:5002/generate and the matching IFA_WORKER_TOKEN. Restart npm run dev. Alternatively use a user-controlled authenticated HTTPS endpoint. Free Colab does not provide a stable serving endpoint; do not expose an unauthenticated tunnel. For a private notebook test, load the adapter and generate locally in the GPU notebook. No deployment is automatic.

The Studio chat supplies curated Brain context and uses only the approved configured GPU run. Existing legacy app chat is separate and may still use configured external services; this pilot is not a system-wide private deployment. The pilot does not implement remote GPU provisioning, automatic deployment, or automatic job restart.

## 5. Checks
    python -m compileall foundation
    python -m unittest discover -s foundation -p 'test_*.py'
    npm run lint

GPU training, evaluation and inference must be verified on a real GPU. Do not claim a model is trained from UI state alone.

## Optional Codespaces CPU pilot
The 1.5B BF16 weights are approximately 3.1 GB. CPU LoRA uses float32 here for compatibility and requires considerably more RAM; the 8 GB machine is not supported for CPU training. A 16 GB machine may work if at least 10 GiB is available, but can still run out of memory. Prefer Colab T4. Do not run the web Studio and CPU training concurrently on a small machine. Use Python 3.11 or 3.12 and CPU PyTorch for the CPU experiment.

    hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir /workspaces/models/qwen15b --include '*.safetensors' '*.json' '*.txt' '*.jinja' 'LICENSE' 'README.md' --max-workers 1
    export IFA_BASE_PATH=/workspaces/models/qwen15b
    python foundation/train.py --cpu --train /path/to/private/train.jsonl --eval /path/to/private/eval.jsonl --out /path/to/private/mini-cpu-001 --steps 5

Set HF_TOKEN, IFA_HF_REPO and a distinct IFA_RUN_ID=mini-cpu-001 first. CPU checkpoints remain on that filesystem until copied to private storage; final adapter is uploaded to private registry. A Codespace can time out. For Colab, do not set IFA_BASE_PATH: it downloads the base directly. No claim of GPU or CPU success until tested.

## Local CPU inference baseline (no HF credentials required)
Run llama-server with your original Qwen GGUF, --host 127.0.0.1 --port 8080 -t 2 -c 1024 -np 1. Keep port 8080 unforwarded. Set IFA_FOUNDATION_ENABLED=1, IFA_INFERENCE_MODE=llama-baseline and a random IFA_STUDIO_TOKEN in the private .env, then restart Studio. Open IFA Local Training Lab and connect using the token. Baseline status is checked against /health and generation uses /v1/chat/completions, not a remote API. This mode is explicitly untrained and does not show fictional training metrics. Set IFA_INFERENCE_MODE=approved-gpu to return to the trained worker and private registry. Never use baseline mode to label arbitrary trained weights or claim training success. Keep Codespace Studio port private.

## Daily private use
For a 4096-token window start llama-server with -c 4096 -np 1 (reduce to 2048 if RAM is insufficient). Configure llama-baseline mode as above. Open the private Codespaces port 3000 URL at /ifa or use the link in IFA Local Training Lab. Browser history is ephemeral; the server retains only a bounded recent-turn prompt and retries a context-overflow rejection with shorter prompts. No HF token or external inference provider is required in this mode. Older messages may be omitted; this is not unlimited model memory. The built-in llama.cpp UI at port 8080 is separate and does not use Studio's context trimming. Keep port 8080 unforwarded and port 3000 private. Legacy routes are unchanged and may use external providers; use /ifa for local-only conversations. The production platform is not connected by this development branch.

## IFA chat redesign
The /ifa workspace has a focused Llama Chat-inspired layout: a collapsible conversation sidebar, local search and rename, bottom composer, local connection settings, text-only attachments (small files), Markdown, edit/copy/regenerate, session-only conversations and export. The page uses /api/foundation/chat exclusively and is intended for llama-baseline mode. It reports the last actual token usage and context size only when returned by llama.cpp, rather than estimating an unlimited conversation window. The training dashboard remains at the Studio root. No streamed output is implemented yet. This is a new IFA interface, not an embedded copy of the upstream Llama Chat application; external links and images in generated Markdown are rendered as plain text. Keep the port private.

## Free Colab / Drive-only first run
The updated notebook defaults to Drive-only storage; HF credentials are optional. Prepare reviewed train.jsonl and eval.jsonl under MyDrive/IFA, select GPU, and run the cells. It uses --resume auto and saves every 10 steps, retaining two Trainer checkpoints. The run manifest prevents changing the data or step target under the same run ID. Incomplete checkpoints are skipped if a previous complete checkpoint exists. Inspect status.json in Drive; live web telemetry still requires the private HF registry. A completed run is not automatically restarted. Training a new curriculum from a previous completed adapter, GGUF export, and controlled production registration remain separate work.
