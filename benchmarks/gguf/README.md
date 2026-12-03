# Local trilingual candidate

This CPU evaluation uses the Q4_K_M GGUF of kymv1/Kinyarwanda-ChatGPT-7B-v2. It evaluates an independently trained model. No Bwenge training examples or model updates were applied in this run.

From this directory:

```sh
npm install
curl -fL 'https://huggingface.co/mradermacher/Kinyarwanda-ChatGPT-7B-v2-GGUF/resolve/7d8fa0927858f8ef5320577df8c0a107c98f4407/Kinyarwanda-ChatGPT-7B-v2.Q4_K_M.gguf' -o kin.gguf
node chat.mjs ./kin.gguf
node evaluate.mjs ./kin.gguf direct-run.json
```

The model's SHA-256 is `efa2e94171b4d7f5c9dc45944d9d2f2cdede2f23d1d84944ed5e3c8a73edb3ed`. Chat accepts an optional single question after the model path. Interactive mode keeps the conversation in memory until `/exit`.

## Optional Kinyarwanda translation experiment

The benchmark translates only Kinyarwanda input into English. Its tasks expect a number, name, code or letter, so it scores the generated answer directly. The report retains the original question, machine translation, expected answer and model output. The interactive translation mode additionally translates text replies back into Kinyarwanda. Open-ended translations require separate human evaluation.

The translator is a CTranslate2 conversion of Meta's NLLB-200 distilled 600M. The upstream weights use CC BY-NC 4.0. This optional path is for noncommercial experimentation.

```sh
python -m pip install ctranslate2==4.9.1 sentencepiece==0.2.3
mkdir -p nllb
for file in config.json model.bin shared_vocabulary.txt sentencepiece.bpe.model; do
  curl -fL "https://huggingface.co/JustFrederik/nllb-200-distilled-600M-ct2-int8/resolve/302d78f00e6fdb50a1064059df7c392b735e9d05/$file" -o "nllb/$file"
done
UCX_VFS_ENABLE=n node evaluate.mjs ./kin.gguf translation-run.json ./nllb
BWENGE_RW_TRANSLATOR=./nllb node chat.mjs ./kin.gguf
```

The 30 direct prompts cover ten scenarios phrased in three languages, including three newly written scenarios. All runs use greedy decoding, a 32-token output limit and the earlier exact-match normalization. The earlier 0.5B adapter used Transformers; this candidate uses llama.cpp with quantized weights and automatic chat formatting. The comparison measures each complete configuration.

## Observed exact matches

| Configuration | Development | Prior holdout | New scenarios |
|---|---:|---:|---:|
| Direct English | 4/4 | 3/3 | 3/3 |
| Direct French | 4/4 | 2/3 | 3/3 |
| Direct Kinyarwanda | 0/4 | 0/3 | 0/3 |
| Kinyarwanda via translated input | 1/4 | 1/3 | 2/3 |

For example, the direct model repeated the Kinyarwanda question about remaining pens. With translated input it returned 11, the expected result. For the library-hours question it gave the right time in a full sentence and failed the requested format. The records include both the translations and actual replies.

[Direct predictions](results.json) · [Translated-input predictions](translated_results.json)
