# IFA v1 operations and release criteria

This is an engineering release candidate, not evidence of a capable trained assistant. The native text model, speech recognizer, vision model and experimental voice synthesis model are separate. The VQA adapter learns an image prefix against a frozen compatible native GPT2 checkpoint. It is not a generally trained vision-language model. TTS v2 adds learned utterance duration and a convolutional spectral postnet; it still uses uniform character interpolation and Griffin–Lim, not a production neural vocoder.

## Public dataset manifest
Use exact public HF dataset ID and commit SHA, review the actual license, privacy and consent terms, specify source columns, and select a row cap. E.g.:
~~~
{"kind":"text","dataset":"owner/dataset","revision":"REPLACE_WITH_40_HEX_COMMIT","split":"train","language":"rw","columns":{"text":"text"},"max_rows":10000,"rights_confirmed":false,"license_note":"Record the reviewed license and permitted use"}
~~~
Speech columns: audio, text, speaker. Instruction: question, answer. Vision: image, label (optional label_map). VQA: image, question, answer. Public speech import never assigns synthesis permission. The studio's speech bundle has separate voice_id and tts_consent. Exact normalized deduplication and conflicting-label detection are not semantic or near-duplicate screening. Keep source provenance and independently review quality, bias, language and PII.

## Training and recovery
Open notebooks/IFA_V1_Training.ipynb. Run in Colab, mount Drive, import/prepare data, and select an immutable run name. Repeat the same run name with the same corpus and target steps to recover text training. For native speech, vision, TTS, instruction and VQA, increase the cumulative epoch target with unchanged data and architecture. last.pt saves optimizer and RNG state per completed epoch; best.pt stores best validation weights. A crash mid-epoch can lose that epoch. A new corpus is a new run; optional warm starts only accept matching character/class/voice identities. Legacy runs without fingerprints must be migrated explicitly rather than overwritten. TTS v1 weights cannot be automatically converted to v2. Original baseline remains untouched.

## Persistent approved inference
Provision a private directory on a persistent inference host (not free Colab), with artifacts copied from your authorized storage. Install PyTorch, tokenizers, transformers, numpy, Pillow, soundfile, gradio, ffmpeg and dependencies. Use the matching repository commit. Write a private mapping file such as:
~~~
{"text":"runs/instruction/final","speech":"runs/asr/best.pt","tts":"runs/tts/best.pt","vqa":"runs/vqa/best.pt"}
~~~
Register:
~~~
python scripts/ifa_registry.py --root /srv/ifa register --version candidate-001 --models /srv/ifa/model-map.json
~~~
Benchmark schema is a JSON object with schema:1, independent_confirmed:true and cases. Each case has unique id, kind (text/speech/vqa), language (rw/en/fr), expected text and question for text/vqa. Speech/vqa additionally require a media path relative to benchmark folder, file_sha256 and data_sha256 (normalized decoded data hash). Keep the test set privately held out and pass *all* training manifests for exact overlap checks. Near duplicates, semantic contamination and missing historic manifests cannot be ruled out by the tool.
~~~
python scripts/ifa_registry.py --root /srv/ifa evaluate --version candidate-001 --benchmark /srv/ifa/benchmarks/v1.json --training-manifest /srv/ifa/data/text/rw.jsonl --training-manifest /srv/ifa/data/speech/manifest.jsonl --out /srv/ifa/report.json
~~~
Create a private, operator-reviewed release policy: benchmark_sha256 is the benchmark JSON hash, required_groups maps modality:language to min_count and min_score, voice_review_confirmed is true only after a qualified listener reviews both voices. Choose real thresholds before looking at scores. Compare the same benchmark across model candidates and review regressions. No naturalness score is fabricated. A tiny synthetic fixture is not independent real-world evaluation.
~~~
python scripts/ifa_registry.py --root /srv/ifa promote --version candidate-001 --report /srv/ifa/report.json --policy /srv/ifa/release-policy.json --approve 'reviewed by operator'
~~~
Promotion verifies hashes, group thresholds, no inference errors, human voice review and model load compatibility; updates active.json atomically and preserves previous.json. The host operator is trusted to protect the policy and evaluation files; this is not cryptographically attested external evaluation. Restart the runtime to load the approved stack. Rollback by explicitly reviewing and reactivating a prior known-good manifest.
~~~
# Set IFA_RUNTIME_TOKEN to a long random secret via a private service environment.
python scripts/ifa_runtime.py --root /srv/ifa --port 8765
~~~
Set the same IFA_RUNTIME_TOKEN and IFA_RUNTIME_PORT on the Bwenge web server. Both must be on the same host/network namespace. Keep the inference runtime bound to loopback. The admin-only website routes proxy actual voice/text/VQA requests. No user-provided checkpoint paths or external AI fallback. Inference loads models once at startup; no realtime audio streaming yet.

## Definition of done
- GitHub Actions: Python compilation, native smoke tests, website security audit, types, tests and build.
- Train authorized real datasets, compare held-out benchmarks, perform independent human voice quality review.
- Verify end-to-end on the provisioned inference host, phone and desktop; monitor latency and failures.
- Only approve a release after actual quality measurements. Metadata synchronization does not deploy weights.
