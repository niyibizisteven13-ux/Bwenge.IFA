# Local AI Engine

This folder is for self-contained Python support scripts.

The current app runs from Node/React. Python is optional until installed on the machine, but these files define the path:

- `rag_search.py`: local knowledge search over `ifa_brain/`
- `selfbrain.py`: seven-layer local self-model brain with perception, working memory, long-term memory, reasoner, self-model, executor, metacognition, optional semantic memory, and self-critique belief updates
- `report_generator.py`: business report generation from `ifa_data.json`
- `train_dataset.py`: merge domain datasets into the app training JSONL

No hosted AI API is required.

Run the interactive self-brain with:

```bash
npm run self:brain
```

Optional: try the TabFM-style decision example for business workflow automation:

```bash
python local_ai/tabfm_agent_example.py
```

This script shows a production-style pattern for supplying context to an agent and getting an instant decision for requests such as credit approvals, risk routing, or approval workflows. If the optional TabFM package is installed, it uses the real TabFM backend; otherwise it falls back to a deterministic local policy so the example still runs.

Train the bilingual Kinyarwanda-English self-brain state with:

```bash
npm run self:train
```

Semantic recall is optional. If `chromadb` and `sentence-transformers` are installed locally, `LongTermMemory` persists vector embeddings in `data/selfbrain_chroma/`; otherwise it automatically falls back to keyword recall.

Real local model generation is optional and automatic. If Ollama is running, SelfBrain will call it before falling back to deterministic Markdown generation:

```bash
ollama pull qwen2.5:0.5b
ollama serve
npm run self:status
```

Override the model with:

```bash
set SELFBRAIN_LLM_MODEL=qwen2.5:3b
```

Run quality checks with:

```bash
npm run self:eval
```
