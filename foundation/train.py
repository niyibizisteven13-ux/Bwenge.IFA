"""Single-GPU QLoRA pilot. Run only with reviewed, rights-cleared data."""
import argparse
import json
import math
import os
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

from common import BASE, SYSTEM, approved_rows, validate_splits, registry, run_id, load_base

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--eval", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cpu", action="store_true", help="Experimental CPU LoRA, requires at least 10 GiB available RAM")
    parser.add_argument("--resume", default=None, help="Local Trainer checkpoint directory or auto")
    parser.add_argument("--drive-only", action="store_true", help="Save checkpoints and telemetry locally; no HF credentials needed")
    args = parser.parse_args()
    if args.cpu and args.steps > 50:
        parser.error("CPU pilot is limited to 50 steps; use GPU for larger runs")
    if not 1 <= args.steps <= 100000:
        parser.error("steps must be 1..100000")
    train, test = approved_rows(args.train), approved_rows(args.eval)
    validate_splits(train, test)
    api, repo = (None, None) if args.drive_only else registry()
    rid = run_id()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"base": BASE, "run": rid, "train_sha256": hashlib.sha256(Path(args.train).read_bytes()).hexdigest(), "eval_sha256": hashlib.sha256(Path(args.eval).read_bytes()).hexdigest(), "steps": args.steps, "cpu": args.cpu}
    manifest_path = out / "run_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Run configuration or dataset changed; use a new run ID and output directory")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if args.resume == "auto":
        candidates = sorted((out / "checkpoints").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1, reverse=True)
        args.resume = next((str(p) for p in candidates if p.name.split("-")[-1].isdigit() and all((p / name).is_file() for name in ("trainer_state.json","optimizer.pt","scheduler.pt","adapter_model.safetensors","rng_state.pth"))), None)
    if args.resume is None and any((out / "checkpoints").glob("checkpoint-*")):
        raise RuntimeError("Existing checkpoints are incomplete or resume was not requested; inspect them before restarting")
    if (out / "status.json").exists() and json.loads((out / "status.json").read_text()).get("state") == "awaiting_review":
        raise RuntimeError("This run has completed; review its saved adapter instead of retraining")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    max_length = 256 if args.cpu else 1024
    history = []
    status = {"run": rid, "base": BASE, "state": "loading", "step": 0,
              "total": args.steps, "history": history,
              "train_rows": len(train), "eval_rows": len(test),
              "device": "cpu" if args.cpu else "cuda"}
    last_sent = 0.0

    def publish(force=False):
        nonlocal last_sent
        if not force and time.monotonic() - last_sent < 30:
            return
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        if torch.cuda.is_available():
            status["gpu"] = torch.cuda.get_device_name(0)
            status["gpu_allocated_gib"] = round(torch.cuda.memory_allocated() / 2**30, 2)
        target = out / "status.json"
        temporary = out / "status.tmp"
        temporary.write_text(json.dumps(status, allow_nan=False), encoding="utf-8")
        temporary.replace(target)
        if api is not None:
            if api.repo_info(repo, repo_type="model").private is not True:
                raise RuntimeError("Registry is not private")
            api.upload_file(path_or_fileobj=str(target), path_in_repo=f"runs/{rid}/status.json",
                            repo_id=repo, commit_message=f"IFA {rid} telemetry")
        last_sent = time.monotonic()

    class Telemetry(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            status["step"] = state.global_step
            status["total"] = state.max_steps
            entry = {"step": state.global_step}
            for key in ("loss", "eval_loss", "eval_en_loss", "eval_rw_loss", "eval_fr_loss", "learning_rate", "train_tokens_per_second"):
                value = (logs or {}).get(key)
                if isinstance(value, (int, float)) and math.isfinite(value):
                    entry[key] = value
            if len(entry) > 1:
                history.append(entry)
                del history[:-200]
            publish()
        def on_save(self, args, state, control, **kwargs):
            status["checkpoint"] = f"checkpoint-{state.global_step}"
            publish(force=True)

    try:
        publish(force=True)
        model, tokenizer, dtype = load_base(cpu=args.cpu)
        model.config.use_cache = False
        if not args.cpu:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM", target_modules=["q_proj","k_proj","v_proj",
            "o_proj","gate_proj","up_proj","down_proj"]))
        # Ensure a local download still records the canonical base in adapter metadata.
        model.peft_config["default"].base_model_name_or_path = BASE
        def dataset(rows):
            items = []
            for row in rows:
                prompt = [{"role":"system","content":SYSTEM},
                          {"role":"user","content":row["question"]}]
                completion = [{"role":"assistant","content":row["answer"]}]
                tokens = tokenizer.apply_chat_template(prompt + completion, tokenize=True)
                if len(tokens) > max_length:
                    raise ValueError(f"A reviewed example exceeds {max_length} tokens; shorten before training")
                items.append({"prompt":prompt, "completion":completion})
            return Dataset.from_list(items)
        config = SFTConfig(
            output_dir=str(out / "checkpoints"), max_steps=args.steps,
            per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=4, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant":False},
            max_length=max_length, completion_only_loss=True, packing=False,
            use_cpu=args.cpu,
            learning_rate=1e-4, fp16=dtype==torch.float16, bf16=dtype==torch.bfloat16,
            optim="adamw_torch" if args.cpu else "paged_adamw_8bit", logging_steps=1, eval_strategy="steps",
            eval_steps=25, save_steps=10, save_total_limit=2, report_to="none",
            seed=42, include_tokens_per_second=True)
        trainer = SFTTrainer(model=model, args=config, train_dataset=dataset(train),
                             eval_dataset={lang:dataset([r for r in test if r["language"]==lang]) for lang in ("en","rw","fr")},
                             processing_class=tokenizer)
        status["state"] = "evaluating_base"
        publish(force=True)
        def loss_by_language():
            result = {}
            for lang in ("en","rw","fr"):
                loss = trainer.evaluate(eval_dataset=trainer.eval_dataset[lang])["eval_loss"]
                if not math.isfinite(loss):
                    raise RuntimeError("Non-finite evaluation loss")
                result[lang] = loss
            return result
        with model.disable_adapter():
            status["base_loss"] = loss_by_language()
        status["state"] = "training"
        trainer.add_callback(Telemetry())
        publish(force=True)
        trainer.train(resume_from_checkpoint=args.resume)
        status["state"] = "evaluating_adapter"
        publish(force=True)
        status["adapter_loss"] = loss_by_language()
        adapter = out / "adapter"
        trainer.save_model(str(adapter))
        tokenizer.save_pretrained(str(adapter))
        (adapter / "README.md").write_text(
            "---\nlicense: apache-2.0\nbase_model: Qwen/Qwen2.5-1.5B-Instruct\n---\n"
            "# IFA private pilot\nQLoRA adapter; requires original Qwen base. "
            "Experimental; human evaluation required before deployment.\n", encoding="utf-8")
        from huggingface_hub import hf_hub_download
        import shutil
        shutil.copyfile(hf_hub_download(BASE, "LICENSE"), adapter / "LICENSE")
        if api is not None:
            if api.repo_info(repo, repo_type="model").private is not True:
                raise RuntimeError("Registry is not private")
            api.upload_folder(repo_id=repo, folder_path=str(adapter),
                              path_in_repo=f"runs/{rid}/adapter",
                              allow_patterns=["adapter*","*.json","*.jinja","*.txt","*.model","README.md","LICENSE"])
        status["state"] = "awaiting_review"
        status["step"] = trainer.state.global_step
        status["adapter_path"] = str(adapter) if api is None else f"runs/{rid}/adapter"
        publish(force=True)
    except BaseException as exc:
        status["state"] = "failed"
        status["error_type"] = type(exc).__name__
        try:
            publish(force=True)
        except Exception:
            pass
        raise

if __name__ == "__main__":
    main()
