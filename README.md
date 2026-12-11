# Einstein

Einstein is a family of small language models that Breadmaster Labs trains from scratch on free GPUs from Kaggle and
Google Colab. We built every part ourselves: the tokenizer, the model architecture, the training code and the chat
fine-tuning. The project is about finding out how good a language model free compute can train, and which changes to
the architecture actually help at that scale. Every change had to beat a strong baseline at a fixed training budget
before we kept it, and every experiment, including the failed ones, is in the [results log](RESULTS.md).

| Model | Parameters | Description |
|---|---|---|
| [Einstein 249M](https://huggingface.co/breadmaster-labs/Einstein-249M) | 249M (85M non-embedding) | Base model, pretrained on 4B tokens |
| [Einstein Instruct 249M](https://huggingface.co/breadmaster-labs/Einstein-Instruct-249M) | 249M (85M non-embedding) | The base model fine-tuned for casual chat |

The [technical report](reports/einstein-249m.md) explains the architecture, the experiments behind it, the training
runs and the evaluation.

Architecture
------------

Einstein is a transformer in the style of the [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) speedrun
(rotary embeddings, QK-norm, squared ReLU, value residual and the Muon optimizer), with three additions:
- **A copy head**, following [Copy-Paste Language Models](https://arxiv.org/abs/2610.19247), that can copy a token
  from earlier in the text, which helps the model repeat names and phrases.
- **A hashed bigram table** that gives the model a cheap memory of which tokens tend to follow each other.
- **A sampled softmax** that makes training faster by scoring only part of the vocabulary for most of the run.

On a small test model with a fixed 20-minute training budget, they lowered the validation loss from 1.304 to about
1.265 bits per byte. Pretraining Einstein 249M took 38.8 hours (about 68 GPU-hours) on free T4 GPUs, in fp16 since
T4s don't support bf16.

Evaluation
----------

| | Einstein 249M | GPT-2 small | Pythia-160M | SmolLM2-135M |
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

All models were scored zero-shot by `scripts/benchmark.py` on the same examples, using the prompts of EleutherAI's
lm-evaluation-harness. Much of Einstein's lead over GPT-2 small and Pythia-160M probably comes from newer, more
educational training data rather than the architecture; the report discusses this and gives the scores for Einstein
Instruct.

Running the models
------------------

The easiest way is to download a model from Hugging Face, which comes with the code it needs:

```bash
pip install huggingface_hub
hf download breadmaster-labs/Einstein-Instruct-249M --local-dir Einstein-Instruct-249M
cd Einstein-Instruct-249M
pip install -r requirements.txt
python chat.py model.safetensors
```

The model cards for [Einstein 249M](hf/Einstein-249M/README.md) and [Einstein Instruct
249M](hf/Einstein-Instruct-249M/README.md) show how to use the models from Python.

Training your own
-----------------

Install PyTorch for your GPU from [pytorch.org](https://pytorch.org), then the other requirements:

```bash
pip install -r requirements.txt
```

These commands rebuild Einstein 249M and Einstein Instruct 249M. Each step's options, and how to run long jobs across
free Kaggle and Colab sessions, are explained in the [training guide](docs/guide.md).

```bash
# Download and tokenize the pretraining data, and train the tokenizer
python scripts/prepare_data.py --out data/final32k --vocab-size 32768 --sources fineweb=2.5e9 cosmopedia=1.2e9 synth=800e6 soda=280e6 tinystories=300e6 simplewiki=60e6 chat=0

# Pretrain on 4B tokens (on two GPUs: torchrun --standalone --nproc_per_node 2 train.py ...)
python train.py --preset d8 --budget-min 0 --max-tokens 4e9 --seq-len 1024 --device-batch 4 --total-batch 131072 --compile --data data/final32k --seed 0 --tag final --set d_model=768 n_layers=12 n_heads=12 --mix fineweb=0.50 cosmopedia=0.20 synth=0.15 simplewiki=0.05 soda=0.05 tinystories=0.05

# Prepare the chat data and fine-tune
python scripts/prepare_chat.py --data data/final32k --out data/chat-short --max-tokens 100e6 --drop-roleplay --max-reply-words 300 --max-conversation-tokens 1024 --repeat everyday-conversations=8 self-oss-instruct=0
python finetune.py runs/<pretraining run>/model.pt --max-tokens 20e6 --device-batch 8 --data data/chat-short --persona-weight 0.01 --casual-weight 0.1 --replay fineweb=0.10 cosmopedia=0.05 synth=0.05 soda=0.05
```

For quick experiments, `train.py` trains for a fixed number of minutes instead, so ideas can be compared on a small GPU:

```bash
python train.py --preset d6 --budget-min 10 --seed 0 --tag baseline
python train.py --preset d6 --budget-min 10 --seed 0 --tag no-copy --set copy_dim=0
```

Repository layout
-----------------

```
bm/                  model, optimizer, data loading, evaluation and generation code
bm/models/           architectures; baseline.py is Einstein
train.py             pretraining
finetune.py          chat fine-tuning
chat.py, sample.py   talk to a chat model, or generate text from any model
scripts/             data preparation, benchmarks, chat data generation, and running jobs on Kaggle and Colab
chat/                hand-written persona conversations, generated casual chats and chat evaluation sets
reports/             technical reports
hf/                  the Hugging Face model cards
docs/guide.md        training guide
RESULTS.md           results of every experiment
```

License
-------

The code and the models are released under the [Apache 2.0 license](LICENSE). The training data comes from public
datasets under their own licenses, which the technical report lists.

Citation
--------

```bibtex
@misc{breadmasterlabs2026einstein,
    title = {{Einstein}: Small Language Models Trained on Free Compute},
    author = {{Breadmaster Labs}},
    year = {2026},
    url = {https://github.com/Breadmaster-Labs/einstein}
}
```

Note: Einstein is just the model's name and has nothing to do with Albert Einstein.
