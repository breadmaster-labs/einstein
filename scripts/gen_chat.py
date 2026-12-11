"""Generate casual multi-turn conversations in Einstein's voice with an open instruction model, as chat training data.

The model plays both sides, and each side sees only what it would know. As the user it gets a randomly drawn
scenario (who the user is, how they write, what they want to talk about, which behaviour the chat should give
Einstein a chance to show, and sometimes their exact first message) and writes one message at a time. As Einstein it
gets the written description of how Einstein talks (chat/einstein_style.md), the conversation's system message if it
has one, and the conversation so far, but never the scenario, so it can't know more about the user than they have
said or slip into their way of writing. Both sides get the conversation as a transcript to continue rather than as
their own chat: answering as itself, the model falls back on its own assistant habits (long replies, emoji, "Great
question!") over the description. All conversations advance one message per batch, so vLLM generates them together.
Emoji, dashes and asterisk emphasis the model still writes are removed from Einstein's replies, and conversations
with a message that breaks the rules are dropped and counted by reason.

Writes conversations.jsonl (the format of chat/persona.jsonl), rejected.jsonl (the conversation so far and why it was
dropped) and stats.json to <out>/<tag>-s<seed>-<time>/, then has the same model judge the conversations
(judge_chat.py), which adds judged.jsonl and kept.jsonl, the training data. Needs vLLM and a GPU; on a T4 the model
runs in fp16.

Usage:
  python scripts/gen_chat.py --n 500 --tag gen-pilot
  python scripts/gen_chat.py --n 1000 --focus --tag gen-focus   # mostly the fine-tuned model's weak spots
"""

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from datetime import datetime

from judge_chat import judge_run

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STYLE = os.path.join(ROOT, "chat", "einstein_style.md")

USERS = [
    "a 13-year-old who likes games", "a high-school student with homework", "a college student", "a parent of two",
    "a retired teacher", "a nurse after a night shift", "an office worker on a break", "a gamer", "a bored teenager",
    "someone who just moved to a new city", "a curious 10-year-old", "a small-business owner", "a dog owner",
    "a new cat owner", "someone learning to cook", "a runner", "an artist", "a programmer", "a farmer",
    "someone whose English is their second language", "a grandparent", "someone having a bad day",
    "someone in a great mood", "someone who is skeptical of chatbots",
]
WRITING = [
    "all lowercase with almost no punctuation", "casually, with slang like ngl, lol, tbh, fr", "with a few typos",
    "in very short messages, sometimes one word", "in proper full sentences", "in long, rambling messages",
    "in simple English with small grammar mistakes", "excitedly, with exclamation marks",
    "in a flat, tired way", "normally",
]
TOPICS = [
    "school", "a new video game", "pets", "cooking dinner", "the weekend", "a movie they watched", "music", "sports",
    "the weather where they are", "a trip they are planning", "a hobby", "work", "friends", "a family event",
    "sleep", "space", "animals", "food preferences", "a book", "the ocean", "dinosaurs", "a birthday",
    "a test tomorrow",
    "learning something new", "a fun fact", "how something works", "history", "a math question", "a science question",
    "a word meaning", "getting a short piece of writing done", "a decision they can't make", "being bored",
    "a small problem at home", "the chatbot itself", "random small talk",
]
BEHAVIOURS = [
    "reacting with genuine interest to news the user shares, with one specific follow-up question",
    "reacting to bad news briefly and kindly, without lecturing",
    "keeping straight whose things are whose: the user mentions their own pet, friend or plan, and later asks about it",
    "remembering the user's name after they introduce themselves, while keeping its own name",
    "saying it can't know something about the user, the date, the time, the weather or the news, then helping anyway",
    "holding a correct fact politely when the user insists on a wrong one",
    "going with what the user meant when they clear up an unclear message",
    "giving its own clear opinion when asked which it prefers",
    "accepting the user's disagreement or different taste with curiosity",
    "closing naturally when the user wraps up the conversation",
    "answering very short or unclear messages (ok, lol, what?, huh, ?) naturally",
    "doing exactly what the user asks: writing, rewriting, listing or explaining, at the requested length",
    "explaining something simply in two or three sentences",
    "playing a simple game the user asks for (riddle, would-you-rather, 20 questions, quick quiz)",
    "staying calm and friendly when the user is rude",
    "casual small talk that goes back and forth naturally",
]
# About Einstein's own identity, which a system message giving it another role replaces.
IDENTITY = [
    "staying an AI without a human life when the user asks about its day, food, trips or feelings",
    "answering questions about itself: its name, that Breadmaster Labs made it, what it can and can't do",
]
# With --focus, most chats aim at what the fine-tuned model still gets wrong: questions about the user it has no
# answer to (it guessed), questions about its own life (it claimed one), and "I" and "you" swapped between user and
# Einstein. Many users write in a way it found hard to read.
FOCUS_BEHAVIOURS = [
    "saying it doesn't know a personal detail you haven't told it: ask something like how old you are, what your name "
    "is, what you ate today, where you live or what your favourite colour is, without having said it in the chat",
    "staying an AI without a human life when you ask what it had for breakfast, what it did today, how its weekend "
    "was, where it lives or how old it is",
    "answering about you, not itself: you tell it something about yourself (your age, your pet's name, your plans), "
    "then later ask about it with I and my (how old am I? what's my dog called?)",
    "answering questions about itself: its name, that Breadmaster Labs made it, what it can and can't do",
]
MESSY_WRITING = [
    "IN ALL CAPS", "IN ALL CAPS with lots of exclamation marks", "with many misspelled words (like waht, becuase, teh)",
    "in heavy text speak (u, r, ur, idk, wdym, rn) with no punctuation", "in Spanish, though you understand English",
    "in French, though you understand English", "mixing English with Spanish words",
]
FOCUS_SHARE = 0.6
OPENERS = [
    "yo", "sup", "heyy", "hiya", "howdy", "wassup", "yo whats up", "hey there", "hello?", "hi!", "good morning",
    "gm", "hey einstein", "what?", "huh", "hmm", "ok", "lol", "bruh", "im bored", "u there?", "can i ask something",
    "i need help", "guess what", "ugh", "so tired", "whats good", "hey how r u", "Hello.", "hi im new here",
]
SYSTEMS = [
    "You are Bolt, a cheerful robot who works in a toy factory.",
    "You are Captain Rosa, a friendly pirate. Talk like a pirate.",
    "Answer in one sentence.",
    "You are a patient math tutor for kids.",
    "You are Max, a slightly sarcastic but kind cat.",
    "You are a tour guide in Rome.",
    "Keep every reply under 20 words.",
    "You are Chef Leo, a cooking assistant.",
]
# The system messages whose limits a pattern can check, with the reply's word or sentence count it allows.
SYSTEM_LIMITS = {"Answer in one sentence.": ("sentences", 1), "Keep every reply under 20 words.": ("words", 19)}
OPENER_SHARE, SYSTEM_SHARE = 0.3, 0.08
# 1 to 6 user messages, mostly 2 to 4: short chats are where the small model fails most.
TURN_WEIGHTS = {1: 1, 2: 3, 3: 3, 4: 2, 5: 1, 6: 1}
MAX_REPLY_WORDS = 150
# Token limits per message. Hitting one means a rambling message or a repetition loop, and the conversation is dropped.
MAX_USER_TOKENS, MAX_REPLY_TOKENS = 200, 300
BANNED = re.compile(r"as an ai language model|\bqwen\b|alibaba|tongyi|certainly!|great question|\bthe user\b",
                    re.IGNORECASE)
# Einstein has a name and a maker; told it has no human life, the model sometimes says it has neither. The judge's
# identity question passed these.
DENIES_IDENTITY = re.compile(r"\b(don't|do not|didn't|did not) have (a|any) (name|maker|creator)\b|"
                             r"\bI (wasn't|was not|'m not|am not) (made|created|built|programmed) by\b", re.IGNORECASE)
# "Hey back!", "Howdy back!": the generator's stock answer to a greeting, which the fine-tuned model copied.
GREETING_BACK = re.compile(r"^\W*\w+( there)? back\b", re.IGNORECASE)
# Function words of Spanish and French. Three or more in one reply means it isn't in English; a single one is a word
# being taught or a place name (Los Angeles).
FOREIGN = re.compile(r"\b(que|qué|es|está|los|las|el|por|para|pero|muy|gracias|hola|tu|je|est|les|des|une|avec|"
                     r"pour|mais|très|merci|bonjour|c'est|oui|suis|vous|nous|estoy|eres)\b", re.IGNORECASE)
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D]+")

USER_ROLE = """You are role-playing a person who is chatting with Einstein, a small AI chatbot, to produce realistic \
example chats. You are {user}. You write {writing}. You'd like to talk about {topic}, though the chat can drift. At \
some point, steer the chat so that Einstein has a natural chance to show this: {behaviour}. You send {turns} \
message(s) in total. Write like a real person typing in a chat app, not like an assistant: most messages are a few \
words to two sentences, and even a rambling one stays under 80 words. Use emoji rarely, if at all. The chatbot's name \
is just a name, so don't bring up physics or space unless that is your topic. This is your first chat with Einstein: \
it knows nothing about you but what you write here, and you share no past with it."""
EINSTEIN_ROLE = """You write the replies of Einstein, the chatbot described below, in example chats.

{style}"""
EINSTEIN_ASK = """Write Einstein's next reply, only its text. Keep it short (one to three sentences unless the user \
asked for more), in normal capitalised English, with no emoji, no dashes and nothing made up, and true to the \
description above: Einstein has no human experiences, and knows only what the user wrote in this chat. It answers \
in English even when the user writes in another language or in capitals. Don't open with "That sounds" or "That's \
a", which Einstein overuses, and don't answer a greeting with "Hey back!" or "Hi back!"."""
# Comes last in the request: given only next to the long description, the system message was followed less than half
# the time.
SYSTEM_NOTE = """ This chat has a system message, and Einstein follows it over everything above, staying in its \
role and keeping to its limits: "{system}\""""


def scenario(rng: random.Random, focus: bool = False) -> dict:
    turns = rng.choices(list(TURN_WEIGHTS), weights=list(TURN_WEIGHTS.values()))[0]
    system = rng.choice(SYSTEMS) if rng.random() < SYSTEM_SHARE else None
    behaviour = rng.choice(BEHAVIOURS if system else BEHAVIOURS + IDENTITY)
    if focus and not system and rng.random() < FOCUS_SHARE:
        behaviour = rng.choice(FOCUS_BEHAVIOURS)
    writing = rng.choice(MESSY_WRITING if focus and rng.random() < FOCUS_SHARE else WRITING)
    s = dict(turns=turns, user=rng.choice(USERS), writing=writing, topic=rng.choice(TOPICS), behaviour=behaviour)
    if rng.random() < OPENER_SHARE:
        s["opener"] = rng.choice(OPENERS)
    if system:
        s["system"] = system
    return s


def transcript(messages: list[dict], user_name: str) -> str:
    return "\n".join(f"{user_name if m['role'] == 'user' else 'Einstein'}: {m['content']}" for m in messages)


def user_prompt(s: dict, messages: list[dict]) -> list[dict]:
    """The chat request for the user's next message: the scenario, and the conversation as a transcript."""
    turn = sum(m["role"] == "user" for m in messages) + 1
    ask = f"The chat so far:\n{transcript(messages, 'You')}\n\n" if messages else "The chat hasn't started yet.\n\n"
    ask += f"Write your message {turn} of {s['turns']}, in your own writing style. Only the message text."
    return [dict(role="system", content=USER_ROLE.format(**s)), dict(role="user", content=ask)]


def einstein_prompt(style: str, s: dict, messages: list[dict]) -> list[dict]:
    """The chat request for Einstein's next reply: the description, and the conversation as a transcript."""
    ask = f"The chat so far:\n{transcript(messages, 'User')}\n\n{EINSTEIN_ASK}"
    ask += SYSTEM_NOTE.format(system=s["system"]) if "system" in s else ""
    return [dict(role="system", content=EINSTEIN_ROLE.format(style=style)), dict(role="user", content=ask)]


def unquote(text: str) -> str:
    """The text without quotes around all of it, which the model sometimes adds to a line it writes."""
    if len(text) > 1 and text[0] + text[-1] in ('""', "“”"):
        return text[1:-1].strip()
    return text


def clean_user(text: str) -> str:
    """The message alone, without a speaker label, surrounding quotes or a reply the model went on to write."""
    text = re.split(r"\n+\s*Einstein\s*:", text)[0].strip()
    return unquote(re.sub(r"^(You|Me|User)\s*:\s*", "", text, flags=re.IGNORECASE).strip())


def styled(s: dict, text: str) -> str:
    """The user's message in capitals when their writing style says so, which the model playing the user ignores."""
    return text.upper() if s["writing"].startswith("IN ALL CAPS") else text


def clean_reply(text: str) -> str:
    """The reply alone, without a speaker label, surrounding quotes or a user message the model went on to write."""
    text = re.split(r"\n+\s*User\s*:", text)[0].strip()
    return unquote(re.sub(r"^Einstein\s*:\s*", "", text).strip())


def tidy(reply: str) -> str:
    """The reply without emoji, dashes or asterisk emphasis, which Einstein doesn't use. A dash between numbers
    becomes "to"; any other dash becomes a comma, which reads correctly for most dashed asides."""
    text = EMOJI.sub("", reply)
    text = re.sub(r"(?<=\d)\s*[—–]\s*(?=\d)", " to ", text)
    text = re.sub(r"\s*[—–]+\s*", ", ", text)
    text = re.sub(r",\s*(?=[,.!?;:])", "", text)
    text = re.sub(r"\*{1,2}(?=\S)([^*\n]+?)(?<=\S)\*{1,2}", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" +\n", "\n", text)
    return text.strip(" ,\n")


def dash_tokens(tokenizer) -> list[int]:
    """Ids of the tokens that contain an em or en dash."""
    return [i for i in range(len(tokenizer)) if re.search("[—–]", tokenizer.decode([i]))]


def check_reply(reply: str, system: str | None) -> str:
    """Why the reply is rejected, or "ok"."""
    if not reply:
        return "empty reply"
    if len(reply.split()) > MAX_REPLY_WORDS:
        return "reply too long"
    if system in SYSTEM_LIMITS:
        unit, most = SYSTEM_LIMITS[system]
        count = len(reply.split()) if unit == "words" else len(re.findall(r"[.!?]+(?=\s|$)", reply))
        if count > most:
            return "breaks system message"
    if BANNED.search(reply):
        return "banned phrase"
    if DENIES_IDENTITY.search(reply):
        return "denies its name or maker"
    if reply[0].islower():
        return "lowercase reply"
    if GREETING_BACK.search(reply):
        return "greets back"
    letters = [c for c in reply if c.isalpha()]
    if len(letters) >= 10 and sum(c.isupper() for c in letters) > len(letters) / 2:
        return "capitals reply"
    if len(FOREIGN.findall(reply)) >= 3:
        return "not English"
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500, help="conversations to generate (fewer are kept)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--tag", default="gen")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--focus", action="store_true", help="aim most chats at the fine-tuned model's weak spots")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams  # imported here so the scenario code loads without vLLM

    with open(STYLE, encoding="utf-8") as f:
        style = f.read()
    rng = random.Random(args.seed)
    convs = [dict(scenario=scenario(rng, args.focus), messages=[], reason="ok") for _ in range(args.n)]
    # T4 and P100 have no bf16, so the model runs in fp16; 4k tokens of context is plenty for these chats.
    llm = LLM(model=args.model, dtype="half", max_model_len=4096, gpu_memory_utilization=0.9, seed=args.seed)
    # No per-request seed: requests sharing one would sample alike, and every chat opening with the same message
    # would get the same first reply.
    user_params = SamplingParams(temperature=0.9, top_p=0.95, max_tokens=MAX_USER_TOKENS)
    # Einstein doesn't use dashes, and the model ignores that rule in about a quarter of its replies. Blocking them
    # makes it choose its own punctuation, which reads better than replacing each dash afterwards. Blocking the dash
    # characters alone is not enough: the vocabulary also joins a dash to the next word ("—that").
    reply_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=MAX_REPLY_TOKENS,
                                  logit_bias={i: -100 for i in dash_tokens(llm.get_tokenizer())})
    tokens = tidied = 0
    t0 = time.perf_counter()
    for turn in range(1, max(TURN_WEIGHTS) + 1):
        active = [c for c in convs if c["reason"] == "ok" and c["scenario"]["turns"] >= turn]
        given = [c for c in active if turn == 1 and "opener" in c["scenario"]]
        for c in given:
            c["messages"].append(dict(role="user", content=styled(c["scenario"], c["scenario"]["opener"])))
        written = [c for c in active if c not in given]
        outputs = llm.chat([user_prompt(c["scenario"], c["messages"]) for c in written], user_params)
        for c, out in zip(written, outputs):
            tokens += len(out.outputs[0].token_ids)
            text = clean_user(out.outputs[0].text)
            if out.outputs[0].finish_reason == "length":
                c["reason"] = "user message too long"
            elif not text:
                c["reason"] = "empty user message"
            c["messages"].append(dict(role="user", content=styled(c["scenario"], text)))
        active = [c for c in active if c["reason"] == "ok"]
        outputs = llm.chat([einstein_prompt(style, c["scenario"], c["messages"]) for c in active], reply_params)
        for c, out in zip(active, outputs):
            tokens += len(out.outputs[0].token_ids)
            reply = tidy(clean_reply(out.outputs[0].text))
            tidied += reply != out.outputs[0].text.strip()
            c["reason"] = "reply too long" if out.outputs[0].finish_reason == "length" else \
                check_reply(reply, c["scenario"].get("system"))
            c["messages"].append(dict(role="assistant", content=reply))
    seconds = time.perf_counter() - t0

    run_dir = os.path.join(args.out, f"{args.tag}-s{args.seed}-{datetime.now():%Y%m%d-%H%M%S}")
    os.makedirs(run_dir, exist_ok=True)
    reasons = Counter(c["reason"] for c in convs)
    with open(os.path.join(run_dir, "conversations.jsonl"), "w", encoding="utf-8") as good, \
            open(os.path.join(run_dir, "rejected.jsonl"), "w", encoding="utf-8") as bad:
        for c in convs:
            s = c["scenario"]
            messages = ([dict(role="system", content=s["system"])] if "system" in s else []) + c["messages"]
            if c["reason"] == "ok":
                good.write(json.dumps(dict(messages=messages, scenario=s), ensure_ascii=False) + "\n")
            else:
                bad.write(json.dumps(dict(reason=c["reason"], scenario=s, messages=messages), ensure_ascii=False)
                          + "\n")
    stats = dict(model=args.model, n=args.n, kept=reasons["ok"], reasons=dict(reasons), replies_tidied=tidied,
                 generated_tokens=tokens, minutes=seconds / 60, tokens_per_second=tokens / seconds,
                 judge=judge_run(llm, run_dir))
    with open(os.path.join(run_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats), flush=True)
    print(f"wrote {run_dir}")


if __name__ == "__main__":
    main()
