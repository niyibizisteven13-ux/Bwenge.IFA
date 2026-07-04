# Esoko AI Mobile On-Device Plan

This plan moves Esoko/SelfBrain from a desktop or server process onto a phone using a quantized GGUF model. The goal is a private, offline assistant that can still keep conversation state, local memory, markdown output, and safety checks.

## Target Architecture

```txt
Mobile UI
  -> Chat Session Store
  -> Context Builder
  -> Local Memory Retriever
  -> On-Device GGUF LLM
  -> Quality/Safety Pass
  -> Markdown Renderer
```

The mobile app should not call `server.ts` for normal chat. It should run a small local model directly on device and keep a compact version of Esoko memory in app storage.

## Recommended Models

| Model | Quantization | Approx Size | Minimum RAM | Notes |
| --- | --- | ---: | ---: | --- |
| Qwen2.5 1.5B Instruct | Q4_K_M | 1.0-1.3 GB | 4 GB | Best first mobile target |
| Llama 3.2 3B Instruct | Q4_K_M | 1.8-2.2 GB | 6-8 GB | Better answers, slower |
| Phi 3.5 Mini Instruct | Q4_K_M | 2.2-2.6 GB | 6-8 GB | Strong small reasoning |

Do not bundle GGUF files inside the app package. Put the model in user-accessible or app-private storage after install, then save its path in a manifest.

## Mobile Brain Modules

| Existing Esoko Layer | Mobile Version |
| --- | --- |
| `WorkingMemory` | Last 10-20 chat turns in SQLite or JSON |
| `LongTermMemory` | Small local BM25/keyword index first; vector memory later |
| `AnswerPlan` | Same modes: capability, checklist, comparison, code, step_plan, research_brief |
| `Research` | Offline memory only by default; optional online mode later |
| `Quality Judge` | Lightweight heuristic pass on device |
| `Markdown` | Render markdown, tables, code, and LaTeX in native UI |

## First Build Milestone

1. Load a GGUF model from local storage.
2. Stream tokens into chat UI.
3. Keep a rolling conversation window.
4. Add the Esoko system prompt.
5. Save a model manifest with model path, size, hash, context size, and thread count.
6. Add a small local memory file for user preferences and lessons.
7. Add a safety and quality pass before showing final text.

## Performance Rules

- Start with `n_ctx = 2048`.
- Use 4 threads on most phones.
- Use 2 threads on low-end phones or when overheating.
- Prefer Q4 quantization first.
- Limit generated tokens to 512-768 until performance is known.
- Add a stop button so the user can interrupt generation.
- Save conversation state after each assistant response.

## Privacy Rules

- Default mode must be offline.
- Show a clear indicator: `Offline Local Model`.
- Do not upload prompts, memories, or model files unless the user enables online research.
- Keep memory export/import explicit.

## Files Added

```txt
mobile/README.md
mobile/android/OnDeviceAiEngine.kt
mobile/ios/LocalAiViewModel.swift
scripts/prepare_mobile_model.mjs
```

Use the script below to create a local manifest for a GGUF model:

```bash
npm run mobile:model -- --model C:\path\to\model.gguf --name qwen2.5-1.5b-q4
```

The manifest is written to:

```txt
models/mobile/mobile-model-manifest.json
```
