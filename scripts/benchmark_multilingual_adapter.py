"""Compare a stock instruct model and a small trilingual LoRA on short-answer tasks."""
import argparse
import json
import random
import re
import tempfile
import unicodedata
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_trilingual import corpus

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
CASES = {
    "en": [
        ("subtraction", "A shop sold goods for 8700 francs and spent 3200 francs. Reply with the profit in digits only.", "5500"),
        ("extraction", "Aline arrives on Monday. Eric arrives on Friday. Who arrives last? Reply with the name only.", "Eric"),
        ("sorting", "Put 12, 3, 20 in ascending order. Separate the numbers with commas.", "3,12,20"),
        ("context", "Remember the label ZUMA.", "What was the label? Reply with the label only.", "ZUMA"),
    ],
    "rw": [
        ("subtraction", "Umucuruzi yacuruje amafaranga 8700. Ikiguzi cyose ni amafaranga 3200. Andika inyungu mu mibare gusa.", "5500"),
        ("extraction", "Aline araza ku wa mbere. Eric araza ku wa gatanu. Ni nde uza nyuma? Andika izina gusa.", "Eric"),
        ("sorting", "Andika 12, 3, 20 uhereye ku mubare muto ujya ku munini. Tandukanya imibare ukoresheje utwitso.", "3,12,20"),
        ("context", "Wibuke ijambo ZUMA.", "Ijambo nakubwiye ni irihe? Andika iryo jambo gusa.", "ZUMA"),
    ],
    "fr": [
        ("subtraction", "Une boutique a vendu pour 8700 francs et dépensé 3200 francs. Donne le bénéfice en chiffres uniquement.", "5500"),
        ("extraction", "Aline arrive lundi. Eric arrive vendredi. Qui arrive en dernier ? Donne seulement le prénom.", "Eric"),
        ("sorting", "Classe 12, 3, 20 par ordre croissant. Sépare les nombres par des virgules.", "3,12,20"),
        ("context", "Retiens le code ZUMA.", "Quel était le code ? Réponds uniquement avec le code.", "ZUMA"),
    ],
}


def normalized(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text).strip().rstrip(".")).casefold()


def measure(generate):
    results = []
    for language, tests in CASES.items():
        for task, *prompts, expected in tests:
            messages = [{"role": "user", "content": prompts[0]}]
            if len(prompts) == 2:
                ack = {"en": "OK.", "rw": "Yego.", "fr": "Compris."}[language]
                messages.extend([{"role": "assistant", "content": ack}, {"role": "user", "content": prompts[1]}])
            actual = generate(messages)
            results.append(dict(language=language, task=task, messages=messages, expected=expected,
                                actual=actual, correct=normalized(actual) == normalized(expected)))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tiny_checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--short-answers", action="store_true", help="Add 48 multilingual format examples and train for two passes")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    from neural_engine_train import EngineConfig, TinyGPT, load_tokenizer
    from finance_baseline import reply

    torch.set_num_threads(4)
    torch.manual_seed(1337)
    config = EngineConfig(**json.loads((args.tiny_checkpoint / "config.json").read_text()))
    tiny_tok = load_tokenizer(args.tiny_checkpoint / "tokenizer.json")
    tiny = TinyGPT(tiny_tok.vocab_size, config)
    tiny.load_state_dict(torch.load(args.tiny_checkpoint / "model.pt", weights_only=True))
    tiny.eval()
    report = {"base_model": BASE, "tiny": measure(lambda msgs: reply(tiny, tiny_tok, "\n".join(m["content"] for m in msgs)))}
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)
    model.eval()

    @torch.inference_mode()
    def generate(messages):
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        out = model.generate(ids, attention_mask=torch.ones_like(ids), do_sample=False,
                             max_new_tokens=32, pad_token_id=tokenizer.eos_token_id)
        return tokenizer.decode(out[0, ids.size(1):], skip_special_tokens=True).strip()

    report["stock"] = measure(generate)
    print("Completed stock benchmark", flush=True)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"],
                                            layers_to_transform=[22, 23], task_type="CAUSAL_LM"))
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0002)
    pairs, _ = corpus()
    # Use one training example per language/topic. Keep the evaluation prompts out of training.
    selected = pairs[::6]
    if args.short_answers:
        from multilingual_short_answers import short_answers
        selected += short_answers()
    report["unique_training_examples"] = len(selected)
    if args.short_answers:
        selected = selected * 2
    random.Random(1337).shuffle(selected)
    for index, (question, answer) in enumerate(selected):
        messages = [{"role": "user", "content": question}]
        prefix = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": answer}])
        assert full[:len(prefix)] == prefix
        ids = torch.tensor([full])
        labels = ids.clone()
        labels[:, :len(prefix)] = -100
        optimizer.zero_grad()
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        loss.backward()
        optimizer.step()
        if (index + 1) % 10 == 0:
            print(f"Completed {index + 1}/{len(selected)} training steps", flush=True)
    model.eval()
    report["adapter"] = measure(generate)
    report["training_examples"] = len(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        target = Path(tmp) / "adapter"
        model.save_pretrained(target)
        config_path = target / "adapter_config.json"
        metadata = json.loads(config_path.read_text())
        metadata["base_model_name_or_path"] = BASE
        config_path.write_text(json.dumps(metadata, indent=2))
        (target / "evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        target.rename(args.output)
    for name in ["tiny", "stock", "adapter"]:
        print(name, {lang: sum(row["correct"] for row in report[name] if row["language"] == lang) for lang in CASES})


if __name__ == "__main__":
    main()
