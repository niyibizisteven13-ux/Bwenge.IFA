"""Ask the trained Bwenge LoRA adapter a question."""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmark_multilingual_adapter import BASE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter")
    parser.add_argument("question")
    parser.add_argument("--base", default=BASE)
    args = parser.parse_args()
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    ids = tokenizer.apply_chat_template([{"role": "user", "content": args.question}],
                                        add_generation_prompt=True, return_tensors="pt")
    with torch.inference_mode():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=96,
                             do_sample=False, pad_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(out[0, ids.size(1):], skip_special_tokens=True))


if __name__ == "__main__":
    main()
