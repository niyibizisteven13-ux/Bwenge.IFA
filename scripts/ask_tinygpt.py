"""Generate a reply from a local TinyGPT checkpoint."""
import argparse
import json
from pathlib import Path

import torch

from finance_baseline import reply
from neural_engine_train import EngineConfig, TinyGPT, load_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("question")
    args = parser.parse_args()
    torch.set_num_threads(1)
    tokenizer = load_tokenizer(args.checkpoint / "tokenizer.json")
    config = EngineConfig(**json.loads((args.checkpoint / "config.json").read_text()))
    model = TinyGPT(tokenizer.vocab_size, config)
    model.load_state_dict(torch.load(args.checkpoint / "model.pt", map_location="cpu", weights_only=True))
    print(reply(model.eval(), tokenizer, args.question))


if __name__ == "__main__":
    main()
