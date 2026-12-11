# Einstein 249M: Technical Report

Breadmaster Labs, December 2026

Einstein 249M is a 249M-parameter language model that we trained from scratch on free GPUs, and Einstein Instruct 249M
is the same model fine-tuned for casual chat. This report explains how we built them: the research method, the
architecture and what each part of it is worth, the ideas that failed, the final training run, the chat fine-tuning, and
the evaluation. The weights are on Hugging Face as [Einstein
249M](https://huggingface.co/breadmaster-labs/Einstein-249M) and [Einstein Instruct
249M](https://huggingface.co/breadmaster-labs/Einstein-Instruct-249M).

## 1. Summary

We wanted to find out how good a language model you can train on free compute, and which changes to the architecture
actually help at that scale. The free GPUs available to us were Kaggle's (about 30 hours a week on two T4s) and Google
Colab's (one T4). For quick experiments we used a laptop with a 4 GB RTX 3050.

The final model is a transformer with three additions: a copy head, a hashed bigram table and a sampled-softmax training
loss. On a small test model with a fixed 20-minute training budget, they lowered the validation loss from 1.304 to about
1.265 bits per byte. Pretraining used 4B tokens and 38.8 hours of training time (about 68 GPU-hours): 9.5 hours on one
Colab T4 and 29.3 hours on two Kaggle T4s. Chat fine-tuning took another 39 minutes.

The base model beats GPT-2 small and Pythia-160M on every benchmark we ran except BLiMP, where GPT-2 small is ahead.
Both have as many non-embedding parameters as Einstein, and Pythia-160M was trained on 75 times as much text. Much of
this lead probably comes from our newer, more educational training data rather than the architecture. SmolLM2-135M,
trained on 500 times as much text, beats Einstein on every benchmark.

## 2. Research method

Every change to the model had to pass the same test before we kept it:

- **A fixed training budget.** Each experiment trains for a fixed time (usually 10 or 20 minutes) on the laptop GPU,
  so a change that makes training slower has to earn back the lost steps.
- **Bits per byte on held-out text.** The main score is the loss on held-out FineWeb-Edu text, measured in bits per
  byte of text rather than per token. This doesn't depend on the tokenizer, so models that split text differently
  can be compared fairly. Lower is better.
- **At least two random seeds.** Runs with different seeds differ by about 0.001 to 0.003 bits per byte, so a change
  had to win by clearly more than that, usually at least 0.003, on every seed.
- **Two small test models.** Ideas were first tested on a 6-layer model of width 256 and then rechecked on an 8-layer
  model of width 384, since some gains disappear as models grow.
- **BLiMP alongside.** We also tracked BLiMP, a grammar test, to catch changes that lower the loss without making the
  model better at language.

Each idea has a setting in the code, so it can be switched off again to measure what it's worth. Every run, including
the failed ones, is recorded in the project's results log.

## 3. Architecture

### 3.1 The starting point

We started from a strong modern version of the GPT design rather than the original GPT-2, close to the one in the
[modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) speedrun, where people compete to train a GPT-2-sized
model as fast as possible. It uses:
- rotary position embeddings ([Su et al., 2021](https://arxiv.org/abs/2104.09864)) and normalized queries and keys
  ([Henry et al., 2020](https://arxiv.org/abs/2010.04245))
- a squared-ReLU feed-forward layer ([So et al., 2021](https://arxiv.org/abs/2109.08668))
- a soft cap of 15 on the output logits ([Gemma 2](https://arxiv.org/abs/2408.00118))
- an untied output layer
- value residual ([Zhou et al., 2024](https://arxiv.org/abs/2410.17897)), where each layer can mix in the first
  layer's attention values, and x0 mixing from the speedrun, where each layer can mix in the original token embeddings
- the [Muon](https://kellerjordan.github.io/posts/muon/) optimizer for weight matrices, with AdamW for everything else

New ideas had to beat this baseline, not GPT-2.

The final model has 12 layers of width 768, 12 attention heads and a 1,024-token context. Its byte-level BPE tokenizer
has 32,768 tokens and was trained on the pretraining data. Of its 248.66M parameters, 113M are in the bigram table and
50M in the token embeddings and the output layer, which leaves 85.08M non-embedding parameters.

### 3.2 Copy head

Small models are bad at repeating a name or phrase from earlier in the text, because they have to learn how to do it
from scratch. We follow [Copy-Paste Language Models](https://arxiv.org/abs/2610.19247), which gives the model a direct
way to copy, an idea that goes back to pointer networks for language modelling ([Merity et al.,
2016](https://arxiv.org/abs/1609.07843); [See et al., 2017](https://arxiv.org/abs/1704.04368)). After the last layer,
one extra attention head looks back over the context and chooses earlier positions to copy from. A learned gate then
decides, for each token, how much to trust the copy compared with the normal prediction:

$$p(y) = (1 - g + g\,a_{\text{sink}})\,p_{\text{lm}}(y) + g\,c(y)$$

Here $p_{\text{lm}}$ is the normal prediction, $c(y)$ is the total weight the copy head puts on earlier positions
holding token $y$, and $g$ is the gate. The head also has a "copy nothing" option, like the sentinel in Merity et al.,
and $a_{\text{sink}}$ is the weight it puts there, which goes back to the normal prediction.

Each earlier position offers two tokens to copy: the token at that position, and the token that came right after it. The
second option helps with phrases. If "New York" appeared earlier and the model has just written "New", it can copy
"York".

The loss only needs the mixed probability of the correct token, so the copy head works with the sampled softmax below
during training, and evaluation uses the exact full-vocabulary probability. With a hand-written backward pass, it slows
training by about 2%. The head adds 58,000 parameters. In the final model, about 14% of the probability it gives to the
correct next token comes from copying.

### 3.3 Bigram table

Before every layer, we add a vector taken from a large table, chosen by the current token and the one before it. The
pair of tokens is hashed to one of 147,456 rows, and each layer learns how much of that vector to use. This gives the
model a cheap way to remember which tokens tend to go together, so its first layers don't have to work that out
themselves. The table starts at zero, so at the beginning of training the model is the same as one without it. Similar
hashed n-gram tables appear in the modded-nanogpt speedrun, the [Over-Tokenized
Transformer](https://arxiv.org/abs/2501.16975) and DeepSeek's [Engram](https://arxiv.org/abs/2601.07372).

### 3.4 Sampled softmax

Normally, each training step scores all 32,768 tokens in the vocabulary at every position, and on a small model that
takes up a large part of the step. For the first 90% of training, we score only 4,096 of them: every token that appears
as a correct answer in the batch, the tokens that have been correct answers most often so far, and a random sample of
the rest. As in [Jean et al. (2015)](https://arxiv.org/abs/1412.2007), each sampled token's score is corrected for how
likely it was to be sampled, so the loss approximates the full one, though not exactly. The last 10% of training and all
evaluations use the full vocabulary. This way the model sees more text in the same amount of time. On the 6-layer test
model it made training 15.5% faster, and on the 8-layer model 7.6% faster.

### 3.5 What each addition is worth

These runs used the 8-layer test model, trained for 20 minutes on the laptop GPU.

| Model | Bits per byte | Difference | Seeds |
|---|---|---|---|
| The starting transformer | 1.3038 | | 2 |
| With the copy head, bigram table, sampled softmax and value embeddings | 1.2698 | −0.0340 | 2 |
| The same, without the copy head | 1.2882 | +0.0184 | 1 |
| The same, without the bigram table | 1.2750 | +0.0052 | 1 |
| The same, without the sampled softmax | 1.2738 | +0.0040 | 1 |
| The same, without value embeddings | 1.2668 | −0.0029 | 2 |
| The same, with the copy head also offering the next token | 1.2650 | −0.0048 | 2 |

The copy head made the biggest difference. Value embeddings (extra lookup tables added to the attention values)
improved the 6-layer model by 0.010, but the 8-layer model did better without them, so we left them out. The runs in
the table used a bigram table with 81,920 rows. The final setup, with 147,456 rows and no value embeddings, scored
1.2638 on one seed. Rows with one seed carry the seed-to-seed spread of about 0.001 to 0.003, so the smaller
single-seed differences are rough.

We didn't repeat these measurements at full size, which would have cost more than the whole final training run. The
gains could be smaller there.

## 4. What didn't work

These ideas went through the same test and didn't improve the model enough to keep.

| Idea | Result (bits per byte) |
|---|---|
| A trigram table alongside the bigram table | 0.003 worse |
| A gate that lets the model ignore the bigram table when it doesn't fit, as in DeepSeek's Engram | 0.002 worse |
| A product-key memory layer ([Lample et al., 2019](https://arxiv.org/abs/1907.05242)) | 0.006 worse than giving the same number of parameters to the bigram table |
| A bigram table 20 times the vocabulary size | 0.002 worse on the 6-layer model, and 8% slower |
| A gate on each attention head's output | 0.0015 worse, and 4% slower |
| Smear (blending in the previous token's embedding) | 0.0008 worse |
| Shifting part of each attention key by one position | 0.0003 better, too small to count |
| Training on 256-token sequences first | 0.0018 better, too small to count |
| MUDD connections between layers (MUDDFormer, Xiao et al., 2025) | Crashed in fp16; a fixed version cost about 6% more time per step than it gained |
| Int8 matrix multiplication | Slower than fp16 on a T4 once the cost of converting numbers is included |

We also ruled out some ideas without training them. Multi-token prediction adds another pass through the output layer,
which is already a large share of each step. Mixture-of-depths ([Raposo et al., 2024](https://arxiv.org/abs/2404.02258))
sped up a step by only 10% even when half the tokens skipped two thirds of the layers. Linear attention and state-space
layers have little to gain when attention is a small share of the compute, as it is at these context lengths.

## 5. Pretraining

### 5.1 Data

| Source | Share | What it is |
|---|---|---|
| FineWeb-Edu | 50% | educational web pages |
| Cosmopedia v2 | 20% | synthetic textbooks and stories |
| SYNTH | 15% | synthetic explanations and exercises |
| Simple English Wikipedia | 5% | encyclopedia articles in simple English |
| SODA | 5% | everyday dialogues |
| TinyStories | 5% | short children's stories |

We chose this mix on a 4-layer test model of width 768, trained on 200M tokens. Training on FineWeb-Edu alone gave the
best FineWeb-Edu score, but mixing in the other sources made the model much better on held-out chat conversations and a
little better on BLiMP, at a small cost on FineWeb-Edu. A different mix for the last 40% of training only helped on the
sources it added more of, so the final run used one mix throughout.

### 5.2 Settings

| Setting | Value |
|---|---|
| Tokens | 4.0B, about 47 per non-embedding parameter, a bit over twice the Chinchilla-optimal 20 ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)) |
| Optimizer | Muon (learning rate 0.02, weight decay 0.01) for the weight matrices; AdamW for the embeddings, the output layer, the lookup tables and single-number parameters |
| Batch size | 131,072 tokens |
| Learning rate schedule | Warmup-stable-decay: warmup over the first 2%, then constant, then a straight decline to zero over the last 40% |
| Precision | Mixed precision with fp16 and loss scaling, since T4s don't support bf16; the training loss is also computed in fp16 |
| Hardware | One Colab T4 for 0.67B tokens (9.5 hours, about 21,000 tokens a second), then two Kaggle T4s with data parallelism and `torch.compile` for 3.33B tokens (29.3 hours, 30,000 to 37,000 tokens a second) |

The run moved between machines several times. Free sessions end after 12 hours, so training saves a checkpoint regularly
and can pick up again from it, even on a different machine, a different number of GPUs, or a different precision.
Resuming gave the same result as an uninterrupted run, within normal noise.

The validation score was 1.0566 bits per byte a quarter of the way through, 1.0320 halfway, 1.0030 at three quarters and
0.9504 at the end. Most of the improvement came in the last 40%, while the learning rate was going down.

### 5.3 What we learned about training on T4s

- **Muon and fp16 overflow.** Our first 1B-token runs crashed with NaN losses after 250 to 280 million tokens.
  Without weight decay, Muon keeps making the weights bigger for as long as the learning rate is high. Normalization
  makes the network's output largely independent of the weights' overall size, so nothing in the loss stops this
  growth, but the activations before each normalization grow with the weights. They reached 39,150, which
  is close to the fp16 maximum of 65,504. A weight decay of 0.1 stopped the growth, but it made the model 0.036 bits
  per byte worse at 400M tokens, because the growing weights had also been acting like a slowly falling learning
  rate. A weight decay of 0.01 cut the growth to a third, with no loss in quality at 200M tokens. In the final run,
  the largest layer output stayed at 3,122. Raising Muon's learning rate to 0.04 brought no gain and moved the model
  3.4 times closer to overflow.
- **Bigger batches were faster and just as good.** On a 4-layer test model trained on 200M tokens, batches of 65k and
  131k tokens scored the same (1.105), and both beat a batch of 32k (1.127). The 131k batch also trained 1.65 times as
  fast, because the two GPUs only had to share their gradients a quarter as often. On the full-size model,
  `torch.compile` made training 19% faster, and compiling with the bigger batch made it 86% faster.
- **Two GPUs are slower than they look.** On the 8-layer test model, two T4s trained 1.56 times as fast as one, not
  twice, because they share gradients over PCIe, and 84M of the 96M gradients belonged to the lookup tables and the
  output layer.
- **Each GPU needs its own random seed.** At first, both GPUs picked the same random sample of tokens for the sampled
  softmax. That halved the useful randomness and made the model 0.006 bits per byte worse. Giving each GPU its own
  seed fixed it.
- **Int8 isn't worth it on a T4.** Int8 matrix multiplication is only 1.0 to 1.6 times as fast as fp16 on a T4, and
  once you add the cost of converting numbers to int8, it's slower. Even free conversion would speed up a full
  training step by at most 1.2 times, since the large matrix multiplications are only part of each step.

## 6. Chat fine-tuning

Einstein Instruct was fine-tuned from the base model on 20M tokens, with the learning rate at 0.3 times its pretraining
value. This took 39 minutes on one Kaggle T4. The training data was a mix of four parts.

**SmolTalk conversations.** We used the smol-smoltalk dataset, leaving out coding, role-play where the assistant
pretends to be a person, and any conversation with a reply over 300 words or longer than 1,024 tokens. In a side by
side comparison, the model trained on this filtered set did better in about 11 of 16 conversations where the two
differed.

**Generated casual chats (10% of the training data).** Public chat datasets are mostly tasks and questions, so we
generated casual conversations in Einstein's voice. Qwen3-4B-Instruct-2507 played both sides, starting from random
scenarios and a written description of how Einstein talks. Rules then dropped replies with stock assistant phrases
("Great question", "As an AI language model"), replies in the wrong case or language, and replies where Einstein
denied having a name or a maker. The same model then judged every remaining reply with yes-or-no questions: does it
claim a human life, know something the user never said, ignore the system message, or leave a question unanswered?
Only conversations that passed every check were kept. A second round aimed most conversations at the model's known
weak spots: questions about the user or about Einstein's own life, mixing up "I" and "you", and messy writing with
typos, capitals, Spanish or French. Of 12,000 generated conversations, 7,488 went into training and 200 were held
out.

**Hand-written persona conversations (1%).** About 200 short conversations about who Einstein is, written in many
variants so that the model learns the behaviour rather than a sentence. A larger share made the model recite these
lines in the wrong places.

**Pretraining text (25%).** The pretraining text is there so the model doesn't lose too much of its general language
ability. In an earlier test, fine-tuning on chat alone made the bits-per-byte score 0.077 worse, while mixing
pretraining text back in kept the loss to 0.020.

We gave the model no safety training. At this size, refusals kept triggering on harmless messages, and the model isn't
smart enough to give useful harmful instructions.

## 7. Evaluation

### 7.1 Benchmarks

We compared Einstein with three open models of a similar size: GPT-2 small ([Radford et al.,
2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)),
Pythia-160M ([Biderman et al., 2023](https://arxiv.org/abs/2304.01373)) and SmolLM2-135M ([Allal et al.,
2025](https://arxiv.org/abs/2502.02737)). GPT-2 small, Pythia-160M and Einstein all have 85M non-embedding parameters,
but they were trained on very different amounts of text. Einstein has more parameters in total because of its bigram
table, which adds memory but almost no compute per token.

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
FineWeb-Edu and synthetic textbooks, which are known to raise scores on knowledge and reasoning tests like ARC-Easy and
HellaSwag far more than the older web text behind GPT-2 and Pythia. Part of Einstein's lead on FineWeb-Edu also comes
from having trained on other FineWeb-Edu pages, which GPT-2 and Pythia never saw. The ablations in section 3.5, not this
table, are our evidence for the architecture. Chat training cost Einstein Instruct between 0.4 and 1.9 points on each
test, a common side effect of fine-tuning.

All five models were scored zero-shot by the same script (`scripts/benchmark.py`) on the same examples, using the
prompts of EleutherAI's lm-evaluation-harness. Our GPT-2 scores are within 0.2 points of the harness's published ones on
HellaSwag, ARC-Easy and PIQA, and 1.1 points higher on LAMBADA, because each example here starts with an end-of-text
token. Every model reads at most 1,024 tokens at a time, which is Einstein's context length, and runs in fp32. The
scores are percentages, except for FineWeb-Edu:

1. FineWeb-Edu: bits per byte on about 5 MB of held-out FineWeb-Edu text.
2. BLiMP ([Warstadt et al., 2020](https://arxiv.org/abs/1912.00582)): out of 67,000 pairs of sentences, one
   grammatical and one not, the share where the model gives the grammatical one the higher probability. Chance is
   50%.
3. HellaSwag ([Zellers et al., 2019](https://arxiv.org/abs/1905.07830)): 10,042 everyday scenes from the validation
   set, each with four possible endings. The model's choice is the ending with the highest log-probability per
   character (the harness's `acc_norm`). Chance is 25%.
4. ARC-Easy ([Clark et al., 2018](https://arxiv.org/abs/1803.05457)): 2,376 multiple-choice grade-school science
   questions from the test set. The model's choice is the answer with the highest total log-probability (`acc`).
   Chance is about 25%.
5. PIQA ([Bisk et al., 2020](https://arxiv.org/abs/1911.11641)): 1,838 questions about physical common sense from the
   validation set, each with two possible answers, scored like ARC-Easy. Chance is 50%.
6. LAMBADA ([Paperno et al., 2016](https://arxiv.org/abs/1606.06031)): the 5,153 test passages of the OpenAI version,
   where the last word can only be guessed from the whole passage. A passage counts as correct when the model's greedy
   continuation is exactly that word.

On held-out text from the other pretraining sources, the base model scores 0.863 bits per byte on Simple English
Wikipedia, 0.594 on SYNTH, 0.548 on Cosmopedia, 0.510 on TinyStories and 0.476 on SODA.

### 7.2 Chat behaviour

Loss scores say little about how a chat model behaves, so we also read its replies to 40 held-out test conversations
(three samples each) and to 12 questions about its identity (four samples each). Fine-tuning lowered the loss on
held-out SmolTalk conversations from 1.877 to 1.615.

Einstein Instruct is good at short, casual chat. It names Breadmaster Labs in 34 of 48 replies about who made it,
doesn't claim a human life, remembers what the user said earlier in the conversation, and answers a Spanish greeting
in English. Its weaknesses:
- **Facts and arithmetic are unreliable.** It agrees that dolphins are fish 2 times out of 3, and when asked "What is
  10 + 10?" it explains what addition is instead of answering.
- **It guesses things it can't know,** such as the colour of the user's bedroom.
- **It mixes up "I" and "you".** Asked "how old am I?", it says "I don't have an age".
- **It follows instructions loosely.** It takes on the role in a system message only 1 time out of 3, ignores length
  limits, and doesn't stop lists at the number asked for.
- **It misreads messy writing,** such as typos and ALL CAPS.

These come from the model's size and its 4B tokens of pretraining. Fine-tuning on twice as much chat data didn't help.

## 8. Using the models

Both models are on Hugging Face with their weights in safetensors format and the code that runs them. They use a custom
architecture, so they don't load with `transformers`. Inference speed wasn't a priority, so generation isn't optimized:
there's no KV cache, so the model re-reads the whole context for every new token. It writes about 35 to 40 tokens a
second on a 4 GB laptop GPU, and about 17 on a laptop CPU.

## 9. Data credits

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

## Citation

```bibtex
@misc{breadmasterlabs2026einstein,
    title = {{Einstein}: Small Language Models Trained on Free Compute},
    author = {{Breadmaster Labs}},
    year = {2026},
    url = {https://github.com/Breadmaster-Labs/einstein}
}
```
