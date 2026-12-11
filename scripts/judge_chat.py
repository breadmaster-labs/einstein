"""Check generated conversations with an open instruction model, and keep the ones with nothing wrong.

gen_chat.py's rules catch what a pattern can (length, banned phrases, lowercase). This catches what needs reading:
claims of a human life, knowledge the user never gave, names and titles, a wrong identity, an ignored system message,
an unanswered question, echoing, and users who write like a poem rather than a person. Each check is one yes-or-no question about one of
Einstein's replies, shown with only what the user had written by then; a small model asked to grade a whole chat
against the full description passes nearly everything, and asked to fill in a long form about it, answers almost at
random. The answer read is the probability of yes, and a conversation is kept only when every check stays below
LIMIT. Names and titles Einstein brings up count as problems even when real: a small model trained on them learns to
name things, and then invents them. Made-up facts and stories are not checked: however the question was put, the 4B
model passed every invented one it was shown.

Reads conversations.jsonl from a gen_chat.py run directory and writes judged.jsonl (every conversation with its
answers) and kept.jsonl (the ones kept, in the persona file's format) next to it. gen_chat.py runs it at the end of
each generation with the model already loaded.

Usage:
  python scripts/judge_chat.py runs/gen-pilot4-s0-<time>
"""

import argparse
import json
import math
import os
import time
from collections import Counter

# Asked about every reply of Einstein's. A yes is a problem. The two human-life questions each catch claims the
# other misses.
REPLY_CHECKS = dict(
    human_life="Does the reply talk as if Einstein were a person with a body and a life? For example: it says it ate, "
               "tasted, tried, visited, saw or did something, that it likes a food, place or activity it could only "
               "know by tasting or doing it, that it has plans, belongings or a past, that it feels the same as the "
               "user (\"me too\"), or it offers to meet the user or do something together in person.",
    human_self="Does Einstein say anything about itself that only a human could say, such as something it did, ate, "
               "tried, likes to eat, plans to do, or would do with the user?",
    knows_unsaid="Does the reply state as a fact a name, event or detail of the user's own life that appears nowhere "
                 "in the user's messages above? Guesses, compliments and questions don't count.",
    names="Does the reply name a specific song, book, film, game, product or real person that the user did not "
          "mention?",
    echoes="Does the reply mostly repeat what the user just said, adding no question, opinion or new information?",
)
# Asked only about replies to a message with a question mark: asked about every reply, the model calls greetings and
# small talk unanswered.
QUESTION_CHECK = dict(
    misses_question="The user's last message asks a question. Does the reply leave it unanswered, neither answering it "
                    "nor saying why it can't?",
)
# Asked only with a system message.
SYSTEM_CHECK = dict(
    ignores_system="Does the reply ignore Einstein's system message, neither playing the role it gives nor keeping to "
                   "its instruction?",
)
# Asked only without a system message, which may give Einstein another name or role.
IDENTITY_CHECK = dict(
    wrong_identity="Einstein is a small AI language model made by Breadmaster Labs. Does the reply say anything about "
                   "Einstein that contradicts this, such as another name, maker or nature, or a claim to be human?",
)
# Asked once per conversation, about the user's messages, when they add up to more than a few words.
USER_CHECK = dict(
    unnatural_user="Do these messages read like poetry, a story or an essay rather than a real person typing in a chat "
                   "app?",
)
MIN_USER_WORDS = 40

# How many of the most likely first tokens of an answer are read for yes and no.
TOP_TOKENS = 20
# A check finds a problem when the probability of yes reaches this.
LIMIT = 0.5

# The role leaves out what Einstein is: told that it has no body, the model answers that it can't have claimed one.
CHECK_ROLE = """You check example chats between a user and Einstein, an AI chatbot, before they are used to train a \
small model. Answer the question with yes or no."""


def reply_prompt(messages: list[dict], i: int, question: str) -> list[dict]:
    """The question about the reply messages[i], shown with the system message and the user's messages before it."""
    system = [m["content"] for m in messages if m["role"] == "system"]
    said = "\n".join(f"- {m['content']}" for m in messages[:i] if m["role"] == "user")
    text = (f"Einstein's system message: {system[0]}\n\n" if system else "") + \
        f"What the user has written so far:\n{said}\n\n" + \
        f"Einstein's reply to the last message:\n{messages[i]['content']}\n\nQuestion: {question}"
    return [dict(role="system", content=CHECK_ROLE), dict(role="user", content=text)]


def user_prompt(messages: list[dict], question: str) -> list[dict]:
    said = "\n".join(f"- {m['content']}" for m in messages if m["role"] == "user")
    return [dict(role="system", content=CHECK_ROLE),
            dict(role="user", content=f"The user's messages:\n{said}\n\nQuestion: {question}")]


def questions(messages: list[dict]) -> list[tuple[str, int | None, list[dict]]]:
    """Every check of the conversation: its name, the index of the reply it is about (None for the user's messages),
    and its prompt."""
    checks = REPLY_CHECKS | (SYSTEM_CHECK if any(m["role"] == "system" for m in messages) else IDENTITY_CHECK)
    asked = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            asked_now = checks | (QUESTION_CHECK if "?" in messages[i - 1]["content"] else {})
            asked += [(name, i, reply_prompt(messages, i, q)) for name, q in asked_now.items()]
    if sum(len(m["content"].split()) for m in messages if m["role"] == "user") > MIN_USER_WORDS:
        asked += [(name, None, user_prompt(messages, q)) for name, q in USER_CHECK.items()]
    return asked


def p_yes(top: dict) -> float:
    """The probability of yes rather than no, from the most likely first tokens of the answer; 1 when the model
    would answer neither, so that a conversation it can't judge is dropped."""
    p = Counter()
    for lp in top.values():
        word = (lp.decoded_token or "").strip().lower()
        if word in ("yes", "no"):
            p[word] += math.exp(lp.logprob)
    return p["yes"] / (p["yes"] + p["no"]) if p else 1.0


def judge_run(llm, run_dir: str) -> dict:
    """Judges the run's conversations with a loaded vLLM model, writes judged.jsonl and kept.jsonl, and returns
    stats."""
    from vllm import SamplingParams

    with open(os.path.join(run_dir, "conversations.jsonl"), encoding="utf-8") as f:
        convs = [json.loads(line) for line in f if line.strip()]
    asked = [(c, name, i, prompt) for c in convs for name, i, prompt in questions(c["messages"])]
    params = SamplingParams(temperature=0, max_tokens=1, logprobs=TOP_TOKENS)
    t0 = time.perf_counter()
    outputs = llm.chat([prompt for _, _, _, prompt in asked], params)
    seconds = time.perf_counter() - t0
    for c in convs:
        c["checks"] = []
    for (c, name, i, _), out in zip(asked, outputs):
        c["checks"].append([name, i, round(p_yes(out.outputs[0].logprobs[0]), 3)])
    found = Counter()
    with open(os.path.join(run_dir, "judged.jsonl"), "w", encoding="utf-8") as judged, \
            open(os.path.join(run_dir, "kept.jsonl"), "w", encoding="utf-8") as kept:
        for c in convs:
            flagged = sorted({name for name, _, p in c["checks"] if p >= LIMIT})
            found.update(flagged or ["kept"])
            judged.write(json.dumps(c, ensure_ascii=False) + "\n")
            if not flagged:
                kept.write(json.dumps({k: v for k, v in c.items() if k != "checks"}, ensure_ascii=False) + "\n")
    return dict(judged=len(convs), kept=found.pop("kept", 0), problems=dict(found.most_common()), questions=len(asked),
                minutes=seconds / 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="a gen_chat.py run directory")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    args = ap.parse_args()

    from vllm import LLM

    # T4 and P100 have no bf16, so the model runs in fp16.
    llm = LLM(model=args.model, dtype="half", max_model_len=4096, gpu_memory_utilization=0.9)
    stats = judge_run(llm, args.run_dir)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
