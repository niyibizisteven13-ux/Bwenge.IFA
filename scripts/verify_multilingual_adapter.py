"""Fresh prompts for comparing a saved short-answer adapter against its base."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

from benchmark_multilingual_adapter import BASE, normalized


TESTS = [
    ("en", "One bag costs 400 francs. I paid 1000 francs for one bag. How much change do I receive? Digits only.", "600"),
    ("rw", "Umufuka umwe ugura amafaranga 400. Natanze 1000 ngura umufuka umwe. Bangarurira angahe? Andika umubare gusa.", "600"),
    ("fr", "Un sac coûte 400 francs. Je donne 1000 francs pour un sac. Combien me rend-on ? En chiffres seulement.", "600"),
    ("en", "Visitors came in this order: Nina, Eva, Max. Give the second visitor's name only.", "Eva"),
    ("rw", "Abashyitsi baje muri uru rutonde: Nina, Eva, Max. Andika gusa izina ry'uwaje ari uwa kabiri.", "Eva"),
    ("fr", "Les visiteurs sont entrés dans cet ordre : Nina, Eva, Max. Donne uniquement le prénom de la deuxième personne.", "Eva"),
    ("en", "Order these numbers from least to greatest, separated by commas: 47, 6, 21.", "6,21,47"),
    ("rw", "Shyira 47, 6, 21 mu rutonde kuva ku muto ujya ku munini. Tandukanya imibare n'utwitso.", "6,21,47"),
    ("fr", "Range 47, 6, 21 du plus petit au plus grand. Écris la liste avec des virgules.", "6,21,47"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--base", default=BASE)
    args = parser.parse_args()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32), args.adapter).eval()
    results = []
    with torch.inference_mode():
        for name in ("stock", "adapter"):
            if name == "stock":
                model.base_model.disable_adapter_layers()
            else:
                model.base_model.enable_adapter_layers()
            for language, question, expected in TESTS:
                ids = tokenizer.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True, return_tensors="pt")
                output = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=32,
                                        do_sample=False, pad_token_id=tokenizer.eos_token_id)
                actual = tokenizer.decode(output[0, ids.size(1):], skip_special_tokens=True).strip()
                results.append(dict(model=name, language=language, question=question, expected=expected, actual=actual,
                                    correct=normalized(actual) == normalized(expected)))
    args.report.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    for name in ("stock", "adapter"):
        print(name, {lang: sum(r["correct"] for r in results if r["model"] == name and r["language"] == lang)
                     for lang in ("en", "rw", "fr")})


if __name__ == "__main__":
    main()
