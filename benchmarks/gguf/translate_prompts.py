"""Translate input turns for the short-answer Kinyarwanda benchmark."""
import json
import sys
from pathlib import Path

import ctranslate2
import sentencepiece as spm

directory = Path(sys.argv[1])
source, target = sys.argv[2:] or ["kin_Latn", "eng_Latn"]
encoder = spm.SentencePieceProcessor(model_file=str(directory / "sentencepiece.bpe.model"))
translator = ctranslate2.Translator(str(directory), device="cpu", compute_type="int8", intra_threads=4)
texts = json.load(sys.stdin)
inputs = [[source, *encoder.encode(text, out_type=str), "</s>"] for text in texts]
results = translator.translate_batch(inputs, target_prefix=[[target]] * len(inputs), beam_size=4)
json.dump([encoder.decode(row.hypotheses[0][1:]) for row in results], sys.stdout, ensure_ascii=False)
