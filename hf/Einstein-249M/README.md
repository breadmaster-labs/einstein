---
license: apache-2.0
language:
- en
library_name: pytorch
pipeline_tag: text-generation
tags:
- safetensors
- small-language-model
- from-scratch
- research
datasets:
- HuggingFaceFW/fineweb-edu
- HuggingFaceTB/smollm-corpus
- PleIAs/SYNTH
- wikimedia/wikipedia
- allenai/soda
- roneneldan/TinyStories
---

Einstein 249M
=============

**License**: Apache 2.0 | **Authors**: Breadmaster Labs

> [!NOTE]
> This repository has the weights of **Einstein 249M** in safetensors format, along with the code needed to run them
> (`bm/`). The model uses a custom architecture, so it won't load with `transformers`.
>
> This is the base model. The chat version is
> [Einstein Instruct 249M](https://huggingface.co/breadmaster-labs/Einstein-Instruct-249M).

Einstein 249M is a small language model that Breadmaster Labs trained from scratch using only free GPUs from Kaggle and
Google Colab. We built every part of it ourselves: the tokenizer, the model architecture and the training code. It's a
research project: we wanted to find out how good a language model free compute can train, and which changes to the
architecture actually help at that scale. Training took 38.8 hours on free T4 GPUs (about 68 GPU-hours): 9.5 on one
Colab T4, then 29.3 on two Kaggle T4s.

The details of the architecture, the experiments behind it, the ideas that didn't work and the full evaluation are in
the [technical report](https://github.com/Breadmaster-Labs/einstein/blob/main/reports/einstein-249m.md).

It's most useful as a reference for anyone training small models on limited hardware, and as a starting point for
fine-tuning experiments.

Model Overview
--------------

| Property | Einstein 249M |
|---|---|
| **Type** | Causal language model (base) |
| **Total Parameters** | 248.66M |
| **Non-embedding Parameters** | 85.08M |
| **Layers** | 12 |
| **Hidden Dimension** | 768 |
| **Attention Heads** | 12 (head dimension 64) |
| **Feed-forward Dimension** | 3,072 (squared ReLU) |
| **Context Length** | 1,024 tokens |
| **Vocabulary Size** | 32,768 (byte-level BPE) |
| **Weights** | fp32, 0.99 GB |

Of the 249M parameters, 113M are in the bigram table and 50M in the token embeddings and the output layer.

The model is a transformer with three additions:
- **A copy head** that can copy a token from earlier in the text, which helps the model repeat names and phrases.
- **A bigram table** that gives the model a cheap memory of which tokens tend to follow each other.
- **A sampled softmax** that makes training faster by scoring only part of the vocabulary for most of the run.

On a small test model with a fixed 20-minute training budget, they lowered the validation loss from 1.304 to about 1.265
bits per byte. The copy head follows [Copy-Paste Language Models](https://arxiv.org/abs/2610.19247), and the rest of the
design (rotary embeddings, QK-norm, squared ReLU, value residual and the Muon optimizer) is close to the
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) speedrun. The [technical
report](https://github.com/Breadmaster-Labs/einstein/blob/main/reports/einstein-249m.md) explains how each addition
works, credits the work it builds on, and measures what each one is worth.

Training
--------

| Setting | Value |
|---|---|
| Pretraining data | 4B tokens: FineWeb-Edu 50%, Cosmopedia v2 20%, SYNTH 15%, Simple English Wikipedia 5%, SODA 5%, TinyStories 5% |
| Optimizer | Muon for the weight matrices, AdamW for the rest |
| Precision | Mixed precision with fp16 and loss scaling, since T4s don't support bf16 |
| Hardware | One Colab T4 for 9.5 hours, then two Kaggle T4s for 29.3 hours |

Evaluation
----------

We compared Einstein with three open models of a similar size. GPT-2 small, Pythia-160M and Einstein have the same
number of non-embedding parameters, but they were trained on very different amounts of text. Einstein has more
parameters in total because of its bigram table, which adds memory but almost no compute per token.

| | Einstein | GPT-2 small | Pythia-160M | SmolLM2-135M |
|---|---|---|---|---|
| Total parameters | 249M | 124M | 162M | 135M |
| Non-embedding parameters | 85M | 85M | 85M | 106M |
| Training tokens | 4B | not published (estimates range from 10B to 100B) | 300B | 2T |
| FineWeb-Edu, bits per byte (lower is better) | 0.949 | 1.013 | 1.009 | **0.873** |
| BLiMP | 79.3 | **82.5** | 78.5 | 80.4 |
| HellaSwag | 35.4 | 31.3 | 30.6 | **43.6** |
| ARC-Easy | 54.9 | 43.9 | 44.7 | **64.4** |
| PIQA | 64.9 | 63.1 | 61.8 | **68.0** |
| LAMBADA | 36.3 | 33.7 | 35.7 | **43.6** |

Einstein beats GPT-2 small and Pythia-160M on every test except BLiMP, where GPT-2 small is ahead, even though Pythia
was trained on 75 times as much text. SmolLM2-135M, trained on 500 times as much, beats it on every test.

These comparisons mix architecture with data, and the data probably matters more. Einstein and SmolLM2 trained on
FineWeb-Edu and synthetic textbooks, which raise scores on tests like ARC-Easy and HellaSwag far more than the older web
text behind GPT-2 and Pythia. Part of Einstein's lead on FineWeb-Edu also comes from having trained on other FineWeb-Edu
pages. The ablations in the technical report are our evidence for the architecture.

All models were scored zero-shot by the same script on the same examples, using the prompts of EleutherAI's
lm-evaluation-harness. The scores are accuracies in percent, length-normalized for HellaSwag; chance is 50% on BLiMP and
PIQA and about 25% on HellaSwag and ARC-Easy. FineWeb-Edu is bits per byte on held-out pages. The [technical
report](https://github.com/Breadmaster-Labs/einstein/blob/main/reports/einstein-249m.md) describes each test and how we
checked the script.

Getting Started
---------------

Download the repository and install its requirements. You'll need Python 3.10 or newer. A GPU helps, but it isn't
required.

```bash
pip install huggingface_hub
hf download breadmaster-labs/Einstein-249M --local-dir Einstein-249M
cd Einstein-249M
pip install -r requirements.txt
```

### Generate Text

```python
import torch
from bm.generate import load_for_generation, stream

# Load the model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, tokenizer, meta = load_for_generation("model.safetensors", device)

# A base model continues text, so the prompt is the start of a document
prompt = "The water cycle begins when"
ids = [meta["eot_id"]] + tokenizer.encode(prompt).ids

# Generate a continuation
out = []
for token in stream(model, torch.tensor([ids], device=device), max_new_tokens=80, temperature=0.7, top_k=50,
                    stop_ids=(meta["eot_id"],), no_repeat_ngram=4):
    if token == meta["eot_id"]:
        break
    out.append(token)
print(prompt + tokenizer.decode(out))
```

Every training document started with `<|endoftext|>`, so starting the prompt with it tells the model a new document
begins. The model can only see 1,024 tokens at a time.

In fp32 it writes about 35 to 40 tokens a second on a laptop RTX 3050 (4 GB), and about 17 on a laptop CPU. Inference
speed wasn't a priority, so generation isn't optimized: there's no KV cache, so the model re-reads the whole text for
every new token.

The tokenizer also has the chat tokens (`<|system|>`, `<|user|>`, `<|assistant|>` and `<|end|>`) that Einstein Instruct
uses, so fine-tuning this model for chat needs no changes to the tokenizer.

Limitations
-----------

This is a 249M-parameter model trained on 4B tokens, so expect mistakes:
- **Facts are unreliable.** It writes just as confidently whether it's right or wrong.
- **Long continuations drift** off topic, and sometimes repeat themselves. `no_repeat_ngram` helps with the second.
- **It only really knows English.**

Like any model trained on web text, it can produce false or biased statements.

Data Credits
------------

| Source | License |
|---|---|
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By |
| [Cosmopedia v2](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | ODC-By |
| [SYNTH](https://huggingface.co/datasets/PleIAs/SYNTH) | CC-BY-4.0 |
| [Simple English Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | CC-BY-SA-3.0, GFDL |
| [SODA](https://huggingface.co/datasets/allenai/soda) | CC-BY-4.0 |
| [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | CDLA-Sharing-1.0 |

Thanks to the teams behind these datasets, and to Kaggle and Google Colab for the free GPUs.

Citation
--------

If you find Einstein useful, please consider citing it:

```bibtex
@misc{breadmasterlabs2026einstein,
    title = {{Einstein}: Small Language Models Trained on Free Compute},
    author = {{Breadmaster Labs}},
    year = {2026},
    url = {https://github.com/Breadmaster-Labs/einstein}
}
```

Note: Einstein is just the model's name and has nothing to do with Albert Einstein.
