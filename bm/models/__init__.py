"""Model registry. New architectures register here so the harness can train them.

A model must:
- take a single config dataclass in __init__ and expose it as `.config`
- have `vocab_size` and `max_seq_len` fields in that config
- implement forward(idx, targets=None, reduction="mean"):
    targets is None  -> logits (B, T, vocab)
    otherwise        -> cross-entropy loss (scalar, or per-token if reduction="none")
The harness sets `model.progress`, the fraction of the training budget done, before every step.
A model may also implement eval_stats() -> dict of diagnostics gathered during the last evaluation, which the
harness logs with each validation result.
"""

import dataclasses

from .baseline import Baseline, BaselineConfig

MODELS = {
    "baseline": (Baseline, BaselineConfig),
}

# Size presets shared by all architectures (each model ignores fields it doesn't use). A preset also overrides model
# defaults that measured differently at its size: at d8, value embeddings cost more speed than they gain and a 9 x vocab
# bigram table beats the 5 x default (results log, 2026-11-19).
PRESETS = {
    "d6": dict(d_model=256, n_layers=6, n_heads=4),
    "d8": dict(d_model=384, n_layers=8, n_heads=6, value_embeds=0, bigram_rows=147456),
    "d12": dict(d_model=512, n_layers=12, n_heads=8),
}


def build_model(name: str, preset: str, **overrides):
    cls, cfg_cls = MODELS[name]
    fields = {f.name for f in dataclasses.fields(cfg_cls)}
    unknown = set(overrides) - fields
    if unknown:
        raise ValueError(f"{name} has no config fields {sorted(unknown)}")
    kw = {k: v for k, v in PRESETS[preset].items() if k in fields}
    kw.update(overrides)
    return cls(cfg_cls(**kw))


def model_from_config(name: str, config: dict):
    cls, cfg_cls = MODELS[name]
    return cls(cfg_cls(**config))
