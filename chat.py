"""Chat with a trained model in the terminal, one conversation that remembers its earlier turns.

Usage:
  python chat.py runs/<sft run>/model.pt
  python chat.py runs/<sft run>/model.pt --system "You are a pirate." --temperature 0.7

Type a message and press Enter; /help lists the commands. Replies are drawn as Markdown while they stream (--plain
prints the raw text instead). Ctrl+C while the model is writing stops the reply and keeps what it wrote so far.
"""

import argparse
import io
import re
import sys
import time

import torch
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from bm.chat import encode_chat
from bm.generate import load_for_generation, stream
from bm.runtime import setup_runtime

NAME = "Einstein"
BANNER = """\
███████╗██╗███╗   ██╗███████╗████████╗███████╗██╗███╗   ██╗
██╔════╝██║████╗  ██║██╔════╝╚══██╔══╝██╔════╝██║████╗  ██║
█████╗  ██║██╔██╗ ██║███████╗   ██║   █████╗  ██║██╔██╗ ██║
██╔══╝  ██║██║╚██╗██║╚════██║   ██║   ██╔══╝  ██║██║╚██╗██║
███████╗██║██║ ╚████║███████║   ██║   ███████╗██║██║ ╚████║
╚══════╝╚═╝╚═╝  ╚═══╝╚══════╝   ╚═╝   ╚══════╝╚═╝╚═╝  ╚═══╝""".splitlines()
# One colour per banner row, from a golden crust at the top to the dark bake underneath.
BANNER_COLOURS = ("#FAC775", "#F5B550", "#EF9F27", "#D88A1F", "#BA7517", "#854F0B")
LIGHT_GOLD, GOLD, TEAL, GREY, DIM, EMPTY = "#FAC775", "#EF9F27", "#5DCAA5", "#B4B2A9", "#888780", "#444441"
INDENT = "  "
THEME = Theme({
    "markdown.h1": f"bold {LIGHT_GOLD}",
    "markdown.h1.border": GOLD,
    "markdown.h2": f"bold {LIGHT_GOLD}",
    "markdown.h3": f"bold {GOLD}",
    "markdown.item.bullet": GOLD,
    "markdown.item.number": GOLD,
    "markdown.code": TEAL,
    "markdown.block_quote": GREY,
})
BARE_NUMBER = re.compile(r"^(\s*)(\d+)([.)])(\s*)$", re.MULTILINE)
COMMANDS = (
    ("/help", "show this list"),
    ("/reset", "start a new conversation"),
    ("/clear", "start a new conversation and clear the screen"),
    ("/exit", "quit (so do Ctrl+C and Ctrl+D at the prompt)"),
    ("Ctrl+C", f"while {NAME} is writing: stop the reply"),
)


def fit_context(messages: list[dict], encode, budget: int) -> list[dict]:
    """The latest turns whose encoding fits in `budget` tokens. A system message is always kept, and turns are dropped
    whole from the oldest, so the model never sees a turn cut in half."""
    system = [m for m in messages if m["role"] == "system"]
    turns = [m for m in messages if m["role"] != "system"]
    while len(turns) > 1 and len(encode(system + turns)) > budget:
        turns = turns[1:]
    return system + turns


def show_banner(console: Console) -> None:
    width = max(len(line) for line in BANNER)
    if console.width >= width + 2 * len(INDENT):
        for line, colour in zip(BANNER, BANNER_COLOURS):
            console.print(Text(INDENT + line, style=colour))
        tagline = "by Breadmaster Labs"
        console.print(Text.assemble(INDENT + " " * (width - len(tagline)), ("by ", GREY), (tagline[3:], LIGHT_GOLD)))
    else:
        width = console.width - 2 * len(INDENT)
        console.print(Text.assemble(INDENT, (NAME.upper(), f"bold {LIGHT_GOLD}"), (" by ", GREY),
                                    ("Breadmaster Labs", LIGHT_GOLD)))
    console.print(Text(INDENT + "─" * width, style=EMPTY))


def show_help(console: Console) -> None:
    table = Table(box=None, show_header=False, padding=(0, 2, 0, len(INDENT)))
    table.add_column(style=GOLD)
    table.add_column(style=GREY)
    for command, meaning in COMMANDS:
        table.add_row(command, meaning)
    console.print(table)
    console.print()


def context_bar(used: int, total: int, cells: int = 10) -> Text:
    filled = min(cells, round(cells * used / total))
    return Text.assemble(("━" * filled, GOLD), ("━" * (cells - filled), EMPTY), (f" {100 * used / total:.0f}%", DIM))


def markdown_source(text: str) -> str:
    """The reply as Markdown that shows what the model wrote. A line that is only a number and a full stop or bracket,
    such as the short answer "6.", is escaped, because Markdown reads it as an empty numbered-list item and draws nothing. Two
    trailing spaces make every newline a line break, because Markdown joins the lines of a paragraph into one, which
    would run a poem's lines together."""
    return BARE_NUMBER.sub(r"\1\2\\\3", text).replace("\n", "  \n")


class PlainReply:
    """Prints a reply as raw text while it grows."""

    def __init__(self, console: Console):
        self.console = console
        self.shown = ""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, text: str, final: bool = False) -> None:
        self.console.print(text[len(self.shown):], end="\n" if final else "", markup=False, highlight=False)
        self.shown = text


class MarkdownReply:
    """Draws a reply as Markdown while it grows.

    The whole text is rendered again on every update, because the line being written changes as tokens arrive (a
    closing ** turns a span bold). Lines are printed for good as soon as the model has finished them, so only the
    unfinished line, usually one row, is redrawn: Windows consoles leave stale copies of the screen in the scrollback
    when a redraw moves the cursor up over many rows.
    """

    # Redraws more often than this add nothing visible and only load the console.
    MIN_REDRAW_SECONDS = 1 / 20

    def __init__(self, console: Console):
        self.console = console
        self.printed = 0
        self.last_redraw = 0.0
        self.live = Live(Text(), console=console, auto_refresh=False, transient=True)

    def __enter__(self):
        self.live.start()
        return self

    def __exit__(self, *exc):
        self.live.stop()
        return False

    def update(self, text: str, final: bool = False) -> None:
        if not final and time.time() - self.last_redraw < self.MIN_REDRAW_SECONDS:
            return
        self.last_redraw = time.time()
        lines = self._render(text)
        if final:
            settled = len(lines)
        else:
            # A finished line can still be restyled by a later one, so it settles only once it renders the same on its
            # own as in the whole reply.
            done = self._render(text[:text.rfind("\n") + 1])
            settled = 0
            while settled < min(len(done), len(lines) - 1) and done[settled] == lines[settled]:
                settled += 1
        if settled > self.printed:
            self.live.console.print(Text("\n").join(lines[self.printed:settled]))
            self.printed = settled
        self.live.update(Text("\n").join(lines[self.printed:]), refresh=True)

    def _render(self, text: str) -> list[Text]:
        if not text.strip():
            return []
        out = io.StringIO()
        Console(file=out, width=self.console.width, theme=THEME, force_terminal=True,
                color_system=self.console.color_system).print(Markdown(markdown_source(text)))
        lines = list(Text.from_ansi(out.getvalue().rstrip()).split("\n"))
        for line in lines:
            line.rstrip()
        # Markdown puts a blank line before a list, which would separate the reply from the name above it.
        while lines and not lines[0].plain:
            lines.pop(0)
        return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", help="model.pt of a chat fine-tuned run")
    ap.add_argument("--system", default=None, help="system message placed at the start of the conversation")
    ap.add_argument("--max-reply", type=int, default=400, help="tokens per reply at most")
    # Lower temperatures make the 768 x 12 chat model markedly more accurate on facts (Shakespeare 0/3 at 0.7, 2/3 at
    # 0.3) but make lists loop; 0.4 is the compromise.
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--no-repeat-ngram", type=int, default=4, help="never repeat an n-token run in a reply (0 = off)")
    ap.add_argument("--plain", action="store_true", help="print replies as raw text instead of rendered Markdown")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    console = Console(theme=THEME, highlight=False)

    console.print()
    show_banner(console)
    rt = setup_runtime()
    with console.status(Text(f"waking {NAME} up on {rt.gpu_name} ...", style=GREY), spinner="dots",
                        spinner_style=GOLD):
        model, tokenizer, meta = load_for_generation(args.checkpoint, rt.device)
    eot, end = meta["eot_id"], meta["special_tokens"]["<|end|>"]
    assistant = tokenizer.token_to_id("<|assistant|>")
    max_len = model.config.max_seq_len
    # The reply has to fit in the context window together with the conversation before it.
    budget = max_len - args.max_reply
    params = sum(p.numel() for p in model.parameters())
    # An embedding table is a lookup: each token reads one row of it, so its parameters cost memory but no compute.
    tables = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Embedding))
    info = [
        Text(f"{INDENT}{params / 1e6:.1f}M parameters, {(params - tables) / 1e6:.1f}M active per token · "
             "trained from scratch on free GPUs", style=DIM),
        Text(f"{INDENT}running on {rt.gpu_name} · temperature {args.temperature} · context {max_len:,} tokens",
             style=DIM),
        Text.assemble(INDENT, ("/help", GREY), " for commands", style=DIM),
    ]
    console.print(*info, sep="\n")
    console.print()

    def encode(messages: list[dict]) -> list[int]:
        return encode_chat(tokenizer, messages)[0] + [assistant]

    start = [{"role": "system", "content": args.system}] if args.system else []
    messages = list(start)
    view = PlainReply if args.plain else MarkdownReply

    while True:
        try:
            text = console.input(f"[{TEAL}]you ›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not text:
            continue
        if text == "/exit":
            break
        if text == "/help":
            show_help(console)
            continue
        if text == "/reset":
            messages = list(start)
            console.print(Text(f"{INDENT}new conversation", style=DIM))
            console.print()
            continue
        if text == "/clear":
            messages = list(start)
            # Some terminals erase the screen's contents on a clear instead of keeping them in the scrollback, so blank
            # lines first push everything on screen up into it.
            console.print("\n" * (console.height - 1), end="")
            console.clear()
            console.print()
            show_banner(console)
            console.print(*info, sep="\n")
            console.print()
            continue

        messages.append({"role": "user", "content": text})
        kept = fit_context(messages, encode, budget)
        dropped = len(messages) - len(kept)
        messages = kept
        ids = torch.tensor([encode(messages)], device=rt.device)

        console.print()
        if dropped:
            what = "the oldest message" if dropped == 1 else f"the {dropped} oldest messages"
            console.print(Text(f"{INDENT}({what} dropped to fit the {max_len:,}-token context)", style=DIM))
        console.print(Text(NAME, style=f"bold {GOLD}"))
        reply, stopped, began = [], False, time.time()
        with view(console) as shown:
            try:
                for token in stream(model, ids, args.max_reply, args.temperature, args.top_k, stop_ids=(eot, end),
                                    autocast=rt.autocast, no_repeat_ngram=args.no_repeat_ngram):
                    if token in (eot, end):
                        break
                    reply.append(token)
                    decoded = tokenizer.decode(reply)
                    # A character split across tokens decodes as U+FFFD until its last byte arrives.
                    if not decoded.endswith("�"):
                        shown.update(decoded)
            except KeyboardInterrupt:
                stopped = True
            shown.update(tokenizer.decode(reply), final=True)
        seconds = max(time.time() - began, 1e-9)
        stats = Text(f"{INDENT}{'stopped · ' if stopped else ''}{len(reply)} tokens · {len(reply) / seconds:.1f} tok/s"
                     " · context ", style=DIM)
        console.print(stats + context_bar(ids.size(1) + len(reply), max_len))
        console.print()
        messages.append({"role": "assistant", "content": tokenizer.decode(reply)})


if __name__ == "__main__":
    main()
