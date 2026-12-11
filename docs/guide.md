# Training guide

How to prepare the data, train and fine-tune models, run experiments on free Kaggle and Colab GPUs, and evaluate the
results. The commands are written for Windows PowerShell with a virtual environment in `.venv`; on Linux or macOS, use
`.venv/bin/python` and forward slashes. Every experiment mentioned here is recorded in [RESULTS.md](../RESULTS.md).

## Research protocol

1. **Metric:** validation **bits-per-byte** (bpb) after a fixed amount of
   training time on the local RTX 3050 (4 GB). Bits-per-byte doesn't depend on
   the tokenizer, so architectures that tokenize or chunk text differently are
   compared fairly. Lower is better.
2. **Baseline:** a tuned modern decoder (`bm/models/baseline.py`) with QK-norm,
   ReLU² MLP, value residual, x0 mixing, logit soft-capping and the Muon
   optimizer. New ideas must beat *this*, not GPT-2.
3. **One change at a time,** tested at the small `d6` size with at least two
   seeds. Differences smaller than the seed-to-seed spread don't count.
4. **Winners are re-checked at a larger size** (`d8`/`d12`) before they go into
   a long run. Failed ideas get written down too.

## Setup

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install numpy tokenizers datasets
```

```powershell
.venv\Scripts\python scripts\prepare_data.py --out data/fineweb-edu --vocab-size 16384 --sources fineweb=200e6
```

This streams FineWeb-Edu, trains a 16k byte-level BPE tokenizer (with chat
tokens `<|system|>`, `<|user|>`, `<|assistant|>`, `<|end|>` reserved), and
writes `data/fineweb-edu/train_fineweb.bin` and `val.bin`.

A dataset can hold several sources (`--sources fineweb=200e6 synth=50e6
soda=10e6 ...`; the list is `SOURCES` in `scripts/prepare_data.py`), each in
its own `train_<source>.bin`, all sharing one tokenizer. `train.py --mix
fineweb=0.6 synth=0.25 ...` sets their sampling weights, so different mixes
need no rebuild. Every source also holds out a validation set, which runs
report as `val_bpb_<source>` next to the FineWeb-Edu `val_bpb`. A source
given 0 tokens is validation only, such as `chat`, conversations from
`smol-smoltalk`.

```powershell
.venv\Scripts\python scripts\prepare_blimp.py
```

This downloads BLiMP (67 grammatical phenomena, 1,000 minimal pairs each) to
`data/blimp.tsv`. With that file present, every training run also reports its
BLiMP accuracy: the share of pairs where the model gives the grammatical
sentence the higher log-probability (chance is 50%). It measures grammar
directly, which bpb cannot separate from memorized facts. Runs without the
file (e.g. on Kaggle) skip it.

## Running experiments

```powershell
.venv\Scripts\python train.py --preset d6 --budget-min 10 --seed 0 --tag baseline-d6
```

```powershell
.venv\Scripts\python train.py --preset d6 --budget-min 10 --seed 0 --set value_residual=False --tag no-vres
```

```powershell
.venv\Scripts\python scripts\compare.py --budget 10
```

```powershell
.venv\Scripts\python sample.py runs\<run>\model.pt "The best way to learn is"
```

```powershell
.venv\Scripts\python scripts\blimp.py runs\<run>\model.pt
```

- `--budget-min` is training wall-clock time. Evaluation time is excluded, and
  the learning-rate schedule (warmup, then a 40% linear cooldown) follows budget
  progress, so every model gets a complete schedule.
- `--set key=value` overrides any model config field for ablations.
- `--precision auto` uses bf16 on GPUs with native support (Ampere and newer)
  and fp16 with gradient scaling otherwise (T4, P100).
- Each run writes `runs/<tag>-s<seed>-<time>/` (config, log, checkpoint,
  samples) and appends one line to `runs/results.jsonl`.
- BLiMP is scored after the final bpb evaluation, outside the budget, and
  stored as `blimp` in the results line. `scripts/blimp.py` scores an existing
  checkpoint and lists its 10 weakest paradigms.

Timed experiments go through a queue that runs one job at a time:

```powershell
.venv\Scripts\python scripts\jobs.py add --preset d6 --budget-min 10 --seed 0 --tag wd-d6 --set weight_decay=0.1
```

```powershell
.venv\Scripts\python scripts\jobs.py run
```

```powershell
.venv\Scripts\python scripts\jobs.py status
```

- `add` freezes a copy of `train.py` and `bm/` for the job, so code can be
  edited while the queue runs. Jobs added during a run are picked up.
- `add --script scripts/blimp.py runs/<run>/model.pt` queues any other
  script (a probe, an evaluation) the same way, with its own frozen copy.
- The runner waits until no other heavy process or other Python job of this
  project is running, and restarts a run that one disturbs. A disturbed
  attempt writes no result row.
- `wait <id> ...` blocks until the given jobs finish and prints their final
  lines. Output goes to `runs/queue/<id>/output.log`.

### Sizes (vocab 16k, untied embeddings)

| preset | shape | params (non-embedding) | speed on RTX 3050 4 GB | peak memory | safe `--device-batch` |
|---|---|---|---|---|---|
| `d6` | d=256, 6 layers | 42.5M (4.8M) | ~63k tok/s | 1.43 GB | 8 |
| `d8` | d=384, 8 layers | 83.4M (14.2M) | ~33k tok/s | 2.50 GB | 8 |
| `d12` | d=512, 12 layers | 54.5M (37.7M) | ~10k tok/s | — | 4 |

The `d6` and `d8` rows are the default model (the `d8` preset drops value embeddings and uses a 9 × vocab bigram
table); the `d12` row was measured on the original baseline (no bigram
table, value embeddings, sampled softmax or copy head) and has not been re-measured.

On Windows, going over 4 GB of VRAM doesn't crash; the driver spills into system
RAM and training becomes several times slower. The harness warns when peak
memory passes 85%.

## Experiments on Kaggle

`scripts/kaggle.py` runs job lists on Kaggle's T4 x2 machines, two jobs at a
time, and pulls the results into `runs/results.jsonl`.

- Each push packages the current code into a private script notebook.
  Nothing needs committing or pushing to GitHub first.
- Two jobs share the machine, so compare a Kaggle run only with a reference
  run made on Kaggle. `compare.py` groups results by GPU.

**One-time setup:**
1. Verify the Kaggle account by phone, which GPU notebooks require.
2. Install the CLI with `uv tool install kaggle` and sign in with
   `kaggle auth login`.
3. Set `KAGGLE_USERNAME` to the account name.

**Build a dataset** (tokenizer and token files) on a CPU notebook, which
uses no GPU quota. This creates the notebook `bm-data-mix32k`; jobs then use
`--data data/mix32k` and push with `--data mix32k`. Older datasets (`fw16k`,
`fw24k`, `fw32k`) hold FineWeb-Edu alone, in `train.bin`.

```powershell
.venv\Scripts\python scripts\kaggle.py data mix32k --sources fineweb=200e6 synth=50e6 chat=0
```

**Run a jobs file.** It has one `scripts/jobs.py add` command line per line,
and each training line names its dataset. A line starting with `--ddp` trains
one model on both T4s (data-parallel, through torchrun). It runs alone: it
waits for the lines before it, and the lines after it wait for it.

```powershell
.venv\Scripts\python scripts\kaggle.py push lr-sweep jobs.txt --data fw16k
```

```powershell
.venv\Scripts\python scripts\kaggle.py status lr-sweep
```

```powershell
.venv\Scripts\python scripts\kaggle.py pull lr-sweep
```

`pull` downloads logs, samples and result rows into `runs/kaggle/<name>/`.
It appends rows not seen before to `runs/results.jsonl`. Checkpoints stay on
Kaggle.

## Long runs on Kaggle

Long runs use a token budget (time budgets depend on the GPU), checkpoint
regularly (`--ckpt-every-min`), and stop cleanly before Kaggle's 12-hour
session limit (`--session-hours`). A run that needs several sessions
continues in a new push that attaches the previous one with `--input`; its
run directory appears as `ckpt/<run>`. A resumed run keeps its original
settings; only `--out`, `--data`, `--session-hours`, `--ckpt-every-min` and
`--compile` can change, plus `--max-tokens` while the learning rate is flat
(after warmup, before the cooldown), so a run can grow or shrink to the GPU
time it gets. A run can also resume on a different number of GPUs.

```
# session1.txt
--ddp --preset d8 --budget-min 0 --max-tokens 3e9 --compile ... --data data/<name> --ckpt-every-min 30 --session-hours 11.5
# session2.txt
--ddp --resume ckpt/<run>/checkpoint.pt --data data/<name> --compile --session-hours 11.5
```

```powershell
.venv\Scripts\python scripts\kaggle.py push final-1 session1.txt --data <name>
.venv\Scripts\python scripts\kaggle.py push final-2 session2.txt --data <name> --input final-1
```

### Starting on a free Colab GPU

Colab's free tier lends one T4 for sessions of up to 12 hours, so a long run
can start (or continue) there and save Kaggle quota.
`kaggle.py colab <name> <job file> --data <dataset>` writes
`runs/colab/<name>.ipynb`, a notebook that carries the code. The job file holds one
`train.py` command line without `--ddp`. In each session the notebook
downloads the dataset from Kaggle, resumes from the private Kaggle dataset
`bm-ckpt-<name>` if it exists, trains, and uploads each checkpoint (every 30
minutes) as a new version of that dataset (`scripts/colab_run.py`). Store the
Kaggle API token in the notebook's secrets as `KAGGLE_API_TOKEN`. A Kaggle
session continues the run by attaching the dataset:

```
# kaggle-1.txt
--ddp --resume ckpt/bm-ckpt-<name>/checkpoint.pt --data data/<dataset> --compile --session-hours 11.5
```

```powershell
.venv\Scripts\python scripts\kaggle.py colab final final-colab.txt --data final32k
.venv\Scripts\python scripts\kaggle.py push final-k1 kaggle-1.txt --data final32k --dataset ckpt-final
```

Later Kaggle sessions attach the previous push with `--input`, as above. The
Colab dataset is not updated by Kaggle sessions, so a run that has moved to
Kaggle should not go back to Colab.

Short jobs such as chat fine-tuning run on Colab too. A jobs file of
`--script` lines, the same lines as for Kaggle, each with a `--tag`, becomes a
notebook that runs them one after another (`scripts/colab_jobs.py`). It
downloads the datasets named with `--data` (only the token files the jobs
read), BLiMP and the models in the outputs named with `--input`, and saves
each finished job's run directory (for fine-tuning: model, log, samples and
result row) as the private dataset `bm-<tag>`. `--pip` installs extra packages
first, such as vLLM for `scripts/gen_chat.py`. Run all again after an early disconnect and it skips the jobs
already saved:

```powershell
.venv\Scripts\python scripts\kaggle.py colab chat-rerun runs\kaggle\jobs\chat-rerun.txt --data final32k --data chat-short --input final-k3
```

To try the run's latest checkpoint locally, download it with its `config.json`
(the model's shape) and sample from it; it needs the dataset's tokenizer in
`data/<dataset>`:

```powershell
kaggle datasets download <kaggle user>/bm-ckpt-final -f checkpoint.pt -p runs\final-latest --force
kaggle datasets download <kaggle user>/bm-ckpt-final -f config.json -p runs\final-latest --force
.venv\Scripts\python sample.py runs\final-latest\checkpoint.pt "Once upon a time" --n 3
```

A dataset built with `kaggle.py data <name> ... --chat-tokens 200e6` also
holds the chat fine-tuning files (see the next section), so `finetune.py`
can run on Kaggle too (`--script finetune.py ckpt/<run>/model.pt --out /kaggle/working/runs ...`).

## Chat fine-tuning

The pretrained model becomes a chatbot in a second stage on conversations:
SmolTalk (`HuggingFaceTB/smol-smoltalk`, written for 135M–360M models) plus
the persona examples in `chat/persona.jsonl`, which teach the model who it is
(Einstein by Breadmaster Labs) and how it behaves in conversation. The loss
covers only the assistant's replies, minus any turn marked `"learn": false`,
such as a wrong answer that the next turn corrects. `prepare_chat.py` writes the SmolTalk conversations and
their masks into an existing dataset directory, using its tokenizer.
`finetune.py` reads the persona file itself and draws a fixed share of the
training windows from it (`--persona-weight`), so the persona counts the same
however large the conversation files are, and editing it needs no rebuild.
Windows wrap around the end of a file: the persona file is only a few windows
long, and without wrapping its first and last conversations would be learned
far less often than the rest.
`--replay` mixes pretraining text back in, which keeps most of the general
language ability the stage would otherwise cost:

```powershell
.venv\Scripts\python scripts\prepare_chat.py --data data/mix32k --max-tokens 50e6
.venv\Scripts\python scripts\jobs.py add --script finetune.py runs/<run>/model.pt --max-tokens 20e6 --freeze bigram_embed --replay fineweb=0.10 cosmopedia=0.05 synth=0.05
.venv\Scripts\python sample.py runs/<sft run>/model.pt "Hi! Who are you?" --chat
```

`finetune.py` reports the loss on held-out SmolTalk conversations and on
held-out persona questions (`chat/persona_val.jsonl`, worded differently from
the training ones), in nats per assistant token, before and after, and
FineWeb-Edu bpb and BLiMP after, which
show how much general language ability the stage costs; rows go to
`runs/finetune.jsonl`. On a 4 GB GPU, `--freeze bigram_embed` keeps the
bigram table fixed, which saves ~1.4 GB of gradients and optimizer state.

`prepare_chat.py` can filter the training conversations (validation stays
unfiltered, so chat loss remains comparable): `--drop-roleplay` skips the 7% that
cast the assistant as a person, `--max-reply-words` skips conversations with
long replies, `--max-conversation-tokens 1024` skips those that don't fit one
training window, and `--repeat SOURCE=K` writes a SmolTalk source K times
(0 leaves it out). `--out` writes the files into their own directory, and
`finetune.py --data <dir>` takes only the chat files from there, while the
tokenizer, the replayed text and the evaluation come from the model's
pretraining dataset. On Kaggle, `kaggle.py chat <name> --data <dataset>`
builds such a directory on a CPU notebook, passing any further options to
`prepare_chat.py`; fine-tuning jobs then attach it with `push --data <name>`:

```powershell
.venv\Scripts\python scripts\kaggle.py chat chat-short --data final32k --max-tokens 100e6 --drop-roleplay --max-reply-words 300 --max-conversation-tokens 1024 --repeat everyday-conversations=8 self-oss-instruct=0
```

To talk to a chat model, `chat.py` runs one conversation in the terminal, like
llama.cpp's `llama-cli`: it streams each reply as it is written and keeps the
earlier turns in the prompt, dropping the oldest whole turns once the
conversation outgrows the 1,024-token context (it says so when it does). Replies
are drawn as Markdown with `rich` (bold, lists, headings, code), and a line
under each shows its length, the speed and how full the context is; `--plain`
prints raw text instead. `/help` lists the commands: `/reset` starts a new
conversation, `/clear` does too and clears the screen, `/exit` (or Ctrl+C at the prompt) quits, and Ctrl+C during a
reply stops it. `--system` sets a system message; `--temperature`, `--top-k`
and `--max-reply` tune the sampling. The 768 × 12 model writes ~30–40
tokens/s on the RTX 3050. The look is made for Windows Terminal (the default
on Windows 11); the old console host shows the colours but may draw the
block-letter banner unevenly.

```powershell
.venv\Scripts\python chat.py runs\sft6-c10\model.pt
```

`scripts/export_hf.py` turns a base or chat model into a folder that runs on its own, for the Hugging Face Hub: the
weights as safetensors, the tokenizer, and a copy of the parts of `bm` it needs, plus `chat.py` for a chat model,
without the checkpoint's training settings. Each model has its own folder under `hf/`, named like its Hub repository.
The model cards (`hf/<model>/README.md`) are written by hand and kept in git; the rest is regenerated. `chat.py` and
`load_for_generation` also take the exported `model.safetensors`:

```powershell
.venv\Scripts\python scripts\export_hf.py runs\final\model.pt --out hf\Einstein-249M
```

```powershell
.venv\Scripts\python scripts\export_hf.py runs\sft6-c10\model.pt --out hf\Einstein-Instruct-249M
```

`scripts/benchmark.py` scores Einstein or a Hugging Face model (`hf:<repo>`, needs `transformers`) the same way on
held-out FineWeb-Edu bits per byte, BLiMP, HellaSwag, ARC-Easy, PIQA and LAMBADA, for the comparison in the model
cards. It runs through the job queue, reads the held-out text from `data/final32k/val.bin`, and appends its scores to
`runs/benchmarks.jsonl`.

```powershell
.venv\Scripts\python scripts\jobs.py add --script scripts\benchmark.py hf:openai-community/gpt2
```

To judge a chat model's behaviour, `scripts/chat_eval.py` runs the fixed test
conversations in `chat/eval_conversations.jsonl` (identity, keeping its
opinions, recalling earlier turns, standing firm on facts, following length
and count instructions, knowledge, admitting what it can't know, reasoning,
advice, stories, code, small talk, refusals, system prompts) three times each
and writes the transcripts to `chat_eval.md` beside the model, so fine-tuning
runs can be compared by reading them side by side. About 5 minutes on the
RTX 3050:

```powershell
.venv\Scripts\python scripts\jobs.py add --script scripts/chat_eval.py runs/final-sft/model.pt
```

The persona file was written partly from the failures in that set, so a model
trained on it has seen answers to some of its questions. `chat/eval_holdout.jsonl`
holds 40 conversations that were never used to write training data; keep it
that way, and judge new chat runs on it:

```powershell
.venv\Scripts\python scripts\jobs.py add --script scripts/chat_eval.py runs/final-sft/model.pt --conversations chat/eval_holdout.jsonl --out runs/final-sft/chat_eval_holdout.md
```

Hand-written persona conversations only fix the cases someone thought to
write down, so casual chat is also generated in bulk. `scripts/gen_chat.py`
draws random scenarios (who the user is, how they write, the topic, the
behaviour to show, sometimes their exact first message or a system message)
and has an open instruction model, Qwen3-4B-Instruct-2507 (Apache 2.0) through
vLLM, play both sides one message at a time. The user side gets the scenario;
the Einstein side gets only the description of how Einstein talks in
`chat/einstein_style.md` and the conversation so far, because a model writing
whole conversations let Einstein know the hidden scenario and copy the user's
lowercase. Each side continues a transcript instead of chatting as itself,
because a model answering as itself falls back on its own assistant style
(long replies, emoji, "Great question!"); dashes are blocked while sampling,
and leftover emoji are removed. It keeps the conversations whose replies
follow the rules, in the persona file's format, and counts the rest by reason. The same model then
judges what is left (`scripts/judge_chat.py`) with one yes-or-no question per reply and check: does Einstein claim a
human life, know what the user never said, name songs, books or people, ignore its system message, echo the
user, or leave a question unanswered, and does the user write like a poem rather than a person. A conversation
is kept only when every probability of yes stays under one half, and `kept.jsonl` is the training data. On 43
hand-labelled pilot conversations it dropped 18 of 21 bad ones and kept 18 of 22 good ones; it does not catch
made-up facts. vLLM needs a GPU with more memory than the laptop's, so it runs on Colab:

```powershell
$env:KAGGLE_USERNAME = "<kaggle user>"; .venv\Scripts\python scripts\kaggle.py colab gen-pilot runs/kaggle/jobs/gen-pilot.txt --pip vllm
```

The full set ran on Kaggle's two T4s instead (`runs/kaggle/jobs/gen-chat-kaggle.txt`, 7,200 scenarios in about four
hours; script jobs there need `--out /kaggle/working/runs`, or their output is lost with the session). It kept 5,076
conversations. `scripts/collect_chat.py` checks them again with the current rules (which dropped 21 where Einstein
said it has no name or maker) and writes `chat/casual.jsonl` (4,855) and `chat/casual_val.jsonl` (200 held out).
`finetune.py --casual-weight W` trains on them as a share W of the windows, like the persona file, and reports the
held-out casual loss with the other losses. Kaggle refuses a notebook script over about 1 MB, so pushes carry
`chat/casual.jsonl` as the private dataset `bm-casual-chats` (`kaggle.py upload-casual` after collecting) instead of
in the code.

A second set, `gen_chat.py --focus` (`runs/kaggle/jobs/gen-focus-kaggle.txt`, 4,800 scenarios), aims most chats at
what the models fine-tuned on the first set still got wrong: questions about the user it can't answer, questions
about its own life, "I" and "you" mixed up, and users writing in capitals, with typos or in Spanish or French
(Einstein answers in English). Its rules also drop "Hey back!"-style answers to greetings, which the first set had
taught, and replies in capitals or another language. Collecting both sets together applies those rules to the first
one too.

```powershell
$env:KAGGLE_USERNAME = "<kaggle user>"; .venv\Scripts\python scripts\kaggle.py push gen-chat runs/kaggle/jobs/gen-chat-kaggle.txt --pip vllm
.venv\Scripts\python scripts\collect_chat.py runs/kaggle/gen-chat/runs/gen-chat-1-s1-<time> ...
.venv\Scripts\python scripts\kaggle.py upload-casual
```

## Adding an architecture

Create `bm/models/<name>.py` with a config dataclass and a model class (see the
contract in `bm/models/__init__.py`), register it in `MODELS`, then:

```powershell
.venv\Scripts\python train.py --model <name> --preset d6 --budget-min 10
```

## Layout

```
reports/einstein-249m.md technical report on Einstein 249M and Einstein Instruct 249M
bm/models/baseline.py   tuned baseline transformer
bm/models/__init__.py   model registry and size presets
bm/optim.py             Muon + AdamW
bm/runtime.py           device and mixed-precision setup
bm/data.py              memory-mapped token loader
bm/evaluate.py          bits-per-byte and BLiMP evaluation
bm/generate.py          sampling
bm/chat.py              chat format: conversation tokens and assistant masks
train.py                time-budgeted training harness
sample.py               generate from a checkpoint (--chat for a reply to one user turn)
finetune.py             chat fine-tuning of a pretrained checkpoint
chat/persona.jsonl      hand-written persona conversations
chat/persona_val.jsonl  held-out persona questions
scripts/prepare_chat.py SmolTalk conversations + assistant masks for fine-tuning
scripts/prepare_data.py dataset + tokenizer pipeline
scripts/prepare_blimp.py BLiMP minimal pairs download
scripts/blimp.py        BLiMP score of a checkpoint
scripts/compare.py      results table
scripts/jobs.py         queue of timed runs and other GPU jobs
scripts/kaggle.py       run job lists on Kaggle and pull their results
scripts/kaggle_run.py   the job runner inside a Kaggle notebook
scripts/colab_run.py    one long run on a free Colab GPU, checkpoints kept in a Kaggle dataset
scripts/colab_jobs.py   script jobs (fine-tuning, generation) on a free Colab GPU, each result kept in a Kaggle dataset
scripts/gen_chat.py     generated casual conversations in Einstein's voice (chat/einstein_style.md)
scripts/judge_chat.py   keeps the generated conversations the same model finds nothing wrong with
scripts/collect_chat.py the kept generated conversations as chat/casual.jsonl and casual_val.jsonl
scripts/export_hf.py    a base or chat model as a self-contained folder for the Hugging Face Hub (hf/<model>/)
scripts/benchmark.py    Einstein against Hugging Face models on held-out text and zero-shot benchmarks
hf/<model>/README.md    the Hugging Face model cards
scripts/bench_matmul.py fp16 vs int8 speed of training-step matmuls on the current GPU
```
