# IFA Studio dedicated compute (experimental)

Use only a GPU computer you control or a provider that expressly supports persistent job workers. **Not for free managed Colab.** No compute purchase is made by this integration.

1. In IFA Studio > Compute, register a GPU worker and save the private connection file. It expires after seven days; keep it outside the repository and restrict permissions.
2. On a CUDA Linux GPU with Git and Python, install CUDA-compatible PyTorch according to the official PyTorch instructions, then install the trainer dependencies:
   ```sh
   python -m pip install 'datasets>=3,<5' 'transformers>=4.46,<5' tokenizers accelerate
   git clone https://github.com/niyibizisteven13-ux/Bwenge.IFA.git
   cd Bwenge.IFA
   chmod 600 ~/IFA-dedicated-worker.json
   python -u scripts/studio_dedicated_worker.py --connection ~/IFA-dedicated-worker.json --root ~/ifa-private --confirm-dedicated
   ```
3. Once the dashboard shows a recent heartbeat, select the worker, native language recipe and supported architecture, then Start Training.
4. The worker claims one job, checks out its recorded revision, prepares Kinyarwanda Wikipedia, runs the existing native Transformer trainer and reports measured metrics. No arbitrary shell commands are accepted from the dashboard.
5. Artifacts are in the configured root/bwenge-runs/run UUID. Use an independently authorized persistent mount if desired; direct Google Drive OAuth is not included.

Limitations: text/Wikipedia only; 5m, 25m, 100m profiles subject to actual memory availability. New experiments are initialized separately. Gemini's custom 5M raw checkpoint is not automatically compatible with this trainer; preserve it and its tokenizer/architecture separately. Free Colab still uses interactive notebooks. Cancel queued jobs from the dashboard; stop running jobs on the GPU machine. There is no automatic replay of a claimed job after connection loss, to avoid duplicate training. If an active job is stuck, stop the original process and revoke the old worker; register a new worker for a new experiment. Model recovery/import for dedicated jobs and remote graceful cancellation remain follow-up work. A live GPU and deployment test are required before production use.
