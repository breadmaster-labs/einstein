---
license: apache-2.0
language:
- en
library_name: pytorch
base_model: breadmaster-labs/Einstein-249M
pipeline_tag: text-generation
tags:
- chat
- conversational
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
- HuggingFaceTB/smol-smoltalk
---

Einstein Instruct 249M
======================

**License**: Apache 2.0 | **Authors**: Breadmaster Labs

> [!NOTE]
> This repository has the weights of **Einstein Instruct 249M** in safetensors format, along with the code needed to
> run them (`bm/` and `chat.py`). The model uses a custom architecture, so it won't load with `transformers`.
>
> This is the chat version of [Einstein 249M](https://huggingface.co/breadmaster-labs/Einstein-249M), the base model,
> fine-tuned for casual conversation.

Einstein Instruct 249M is a small chat model that Breadmaster Labs trained from scratch using only free GPUs from Kaggle
and Google Colab. We built every part of it ourselves: the tokenizer, the model architecture, the training code and the
chat fine-tuning. It's a research project: we wanted to find out how good a language model free compute can train, and
which changes to the architecture actually help at that scale. Pretraining took 38.8 hours on free T4 GPUs (about 68
GPU-hours): 9.5 on one Colab T4, then 29.3 on two Kaggle T4s. Chat fine-tuning took another 39 minutes.

The details of the architecture, the experiments behind it, the ideas that didn't work and the full evaluation are in
the [technical report](https://github.com/Breadmaster-Labs/einstein/blob/main/reports/einstein-249m.md).

As a chat assistant it's weak, so please don't rely on its answers. It's most useful as a reference for anyone training
small models on limited hardware.

Model Overview
--------------

| Property | Einstein Instruct 249M |
|---|---|
| **Type** | Causal language model, fine-tuned for chat |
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
| Chat fine-tuning | 20M tokens in 39 minutes on one Kaggle T4: smol-smoltalk conversations, 7,488 casual chats in Einstein's voice generated with Qwen3-4B-Instruct-2507, about 200 hand-written conversations about who Einstein is, and pretraining text mixed back in (25%) |

Evaluation
----------

We compared Einstein with three open models of a similar size. GPT-2 small, Pythia-160M and Einstein have the same
number of non-embedding parameters, but they were trained on very different amounts of text. Einstein has more
parameters in total because of its bigram table, which adds memory but almost no compute per token.

| | Einstein (base) | Einstein Instruct | GPT-2 small | Pythia-160M | SmolLM2-135M |
|---|---|---|---|---|---|
| Total parameters | 249M | 249M | 124M | 162M | 135M |
| Non-embedding parameters | 85M | 85M | 85M | 85M | 106M |
| Training tokens | 4B | 4B + 20M of chat | not published (estimates range from 10B to 100B) | 300B | 2T |
| FineWeb-Edu, bits per byte (lower is better) | 0.949 | 0.972 | 1.013 | 1.009 | **0.873** |
| BLiMP | 79.3 | 78.8 | **82.5** | 78.5 | 80.4 |
| HellaSwag | 35.4 | 35.0 | 31.3 | 30.6 | **43.6** |
| ARC-Easy | 54.9 | 53.0 | 43.9 | 44.7 | **64.4** |
| PIQA | 64.9 | 63.8 | 63.1 | 61.8 | **68.0** |
| LAMBADA | 36.3 | 34.9 | 33.7 | 35.7 | **43.6** |

Einstein beats GPT-2 small and Pythia-160M on every test except BLiMP, where GPT-2 small is ahead, even though Pythia
was trained on 75 times as much text. SmolLM2-135M, trained on 500 times as much, beats it on every test.

These comparisons mix architecture with data, and the data probably matters more. Einstein and SmolLM2 trained on
FineWeb-Edu and synthetic textbooks, which raise scores on tests like ARC-Easy and HellaSwag far more than the older web
text behind GPT-2 and Pythia. Part of Einstein's lead on FineWeb-Edu also comes from having trained on other FineWeb-Edu
pages. The ablations in the technical report are our evidence for the architecture. Chat training cost Einstein Instruct
between 0.4 and 1.9 points on each test, a common side effect of fine-tuning.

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
hf download breadmaster-labs/Einstein-Instruct-249M --local-dir Einstein-Instruct-249M
cd Einstein-Instruct-249M
pip install -r requirements.txt
```

### Chat in the Terminal

```bash
python chat.py model.safetensors
```

`chat.py` shows each reply as it's written and remembers earlier turns:
- `/reset` starts a new conversation, `/exit` quits, and `/help` lists the other commands.
- `--system "..."` sets a system message.
- `--plain` prints plain text instead of formatted Markdown.

In fp32 it writes about 35 to 40 tokens a second on a laptop RTX 3050 (4 GB), and about 17 on a laptop CPU. Inference
speed wasn't a priority, so generation isn't optimized: there's no KV cache, so the model re-reads the whole
conversation for every new token.

### Python

```python
import torch
from bm.chat import encode_chat
from bm.generate import load_for_generation, stream

# Load the model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, tokenizer, meta = load_for_generation("model.safetensors", device)

# End the prompt with the assistant tag so the model writes Einstein's reply
messages = [{"role": "user", "content": "Hi! Who are you?"}]
ids = encode_chat(tokenizer, messages)[0] + [tokenizer.token_to_id("<|assistant|>")]
stop = (meta["eot_id"], meta["special_tokens"]["<|end|>"])

# Generate the reply
reply = []
for token in stream(model, torch.tensor([ids], device=device), max_new_tokens=400, temperature=0.4, top_k=50,
                    stop_ids=stop, no_repeat_ngram=4):
    if token in stop:
        break
    reply.append(token)
print(tokenizer.decode(reply))
```

Each conversation starts with `<|endoftext|>`, followed by `<|role|>text<|end|>` for every turn. The roles are
`system`, `user` and `assistant`, and `bm/chat.py` handles the encoding. To continue a conversation, add the model's
reply as an `assistant` message, add the next user message, and encode the whole conversation again. The sampling
settings above are the same defaults `chat.py` uses. The model can only see 1,024 tokens at a time, so in long
conversations `chat.py` drops the oldest turns.

Limitations
-----------

This is a 249M-parameter model trained on 4B tokens, so expect mistakes:
- **Facts and arithmetic are unreliable,** and it sounds just as confident when it's wrong.
- **It guesses things it can't know** about the user instead of saying it doesn't know.
- **It sometimes mixes up "I" and "you",** answering a question about the user as if it were about itself.
- **It follows instructions loosely,** including system messages, length limits and how many items to list.
- **It works best with plain English,** and often misreads questions with typos or in ALL CAPS.

It's good at short, casual chat. It knows it's a small AI made by Breadmaster Labs, doesn't pretend to have a human
life, and remembers names you mentioned earlier in the conversation.

The model has had no safety training. It's too small to give useful harmful instructions, but like any model trained on
web text, it can produce false or biased statements.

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
| [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | Apache-2.0 |
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Apache-2.0 |

Thanks to the teams behind these datasets and models, and to Kaggle and Google Colab for the free GPUs.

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
