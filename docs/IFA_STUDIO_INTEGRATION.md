# IFA Studio — proposed Bwenge.space integration

Status: design proposal, not deployed. Proposed route: /ifa/studio. English UI, Kinyarwanda-first model development.

## Product navigation
Overview, Dataset Studio, Voice Lab, Vision Lab, Training, Compute, Model Registry, Access & Roles.

## Integration boundary
The Bwenge application owns identity, sessions, workspace authorization and billing. IFA owns versioned training recipes and model implementations. The production backend should expose authenticated workspace-scoped API endpoints rather than publicly exposing a Gradio app or shell. Never pass raw user-controlled commands or paths to workers.

Proposed roles: owner/admin (invite, manage, train, approve deployment), engineer (train approved datasets, request deployment), contributor (upload own authorized samples), reviewer (review approved samples and metrics). Enforce permissions server-side for every request and object. Record audit events; voice recordings require speaker permission, a retention policy and revocation workflow. Private by default. Use signed short-lived object URLs and reject unsafe archive paths, untrusted checkpoint pickle loading, and uploads exceeding limits.

## Compute modes
- Free Colab: export a notebook pinned to an IFA commit and a versioned dataset manifest. User opens the notebook, selects GPU, runs cells in Colab, and imports exported metrics/checkpoints. No persistent remote worker, web UI bypass, or SSH tunnel on free managed Colab. See https://research.google.com/colaboratory/faq.html.
- Dedicated GPU: authenticated worker on supported infrastructure, outbound HTTPS polling, scoped rotating token, heartbeat, bounded leases, cancellation, checkpointing and real telemetry. No arbitrary shell endpoint.
- Store large model artifacts and private recordings in access-controlled object storage or user-authorized Drive, not source control.

## Existing code integration
- Text collection: scripts/kinyarwanda_corpus.py
- Multilingual collection: scripts/native_dataset_collector.py
- Native language pretraining: scripts/native_scale_pretrain.py --languages rw
- Arithmetic prototype: scripts/native_curriculum_baseline.py
- Voice recording: scripts/kinyarwanda_voice_studio.py
- Native speech recognition: scripts/kinyarwanda_asr_train.py

These scripts are prototypes, not certified production services. TTS and image-model training still require implementation. An uploaded image or recording is not a trained model.

## Proposed API (not implemented)
GET /api/ifa/workspaces/:id/models
POST /api/ifa/workspaces/:id/datasets
POST /api/ifa/workspaces/:id/uploads (signed upload initiation)
POST /api/ifa/workspaces/:id/runs (allowlisted recipe + immutable dataset/version + validated hyperparameters)
GET /api/ifa/workspaces/:id/runs/:runId
POST /api/ifa/workspaces/:id/runs/:runId/cancel
GET /api/ifa/workspaces/:id/runs/:runId/events (authorized stream)
POST /api/ifa/workspaces/:id/notebooks (export)
POST /api/ifa/workspaces/:id/artifacts (verified import)
POST /api/ifa/workspaces/:id/models/:modelId/promote (owner approval)

Run states: draft, queued, awaiting_compute, running, checkpointing, succeeded, failed, canceled, interrupted. Report actual metrics only: parameter count, tokens/examples, measured loss, WER/CER, image validation accuracy as appropriate. Distinguish a random initialized architecture from trained weights. Store source commit, dataset hash, split manifest, optimizer state, evaluation report, and model card.

## Release order
1. Confirm Bwenge.space host repository and its authentication contract; private workspace shell, authorization tests.
2. Dataset uploads, provenance and consent; notebook export and artifact import; real Kinyarwanda text training.
3. Voice collection and ASR integration with speaker-held-out evaluation.
4. Vision dataset annotation and image training; TTS with authorized speaker datasets.
5. Dedicated GPU worker, live telemetry, model registry and gated deployment.
6. Scale language architectures toward 1B parameters only when data, compute, and independent evaluation justify it.

Acceptance criteria: users can select data and configure training without typing terminal commands; free Colab executes in its notebook; dedicated jobs are real, cancellable and resumable; all resources are workspace-isolated; metrics are never simulated in production; existing baseline checkpoints remain unchanged.
