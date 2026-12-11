import glob
import json
import os

import numpy as np
import torch


def load_meta(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "meta.json")) as f:
        return json.load(f)


def load_tokens(data_dir: str, name: str) -> np.memmap:
    return np.memmap(os.path.join(data_dir, f"{name}.bin"), dtype=np.uint16, mode="r")


def source_files(data_dir: str, split: str) -> dict[str, np.memmap]:
    """Token files of a split by source: `<split>_<source>.bin`, and `<split>.bin` under the name "" if present."""
    out = {}
    if os.path.exists(os.path.join(data_dir, f"{split}.bin")):
        out[""] = load_tokens(data_dir, split)
    for path in sorted(glob.glob(os.path.join(data_dir, f"{split}_*.bin"))):
        name = os.path.basename(path)[len(split) + 1 : -len(".bin")]
        out[name] = load_tokens(data_dir, f"{split}_{name}")
    return out


class RandomWindows:
    """Samples random (input, target) windows from token files, drawing each window's file by weight."""

    def __init__(self, sources: list[np.ndarray], weights: list[float], seq_len: int, batch_size: int,
                 device: torch.device, seed: int):
        assert all(len(tokens) > seq_len + 1 for tokens in sources)
        self.sources, self.seq_len, self.batch_size, self.device = sources, seq_len, batch_size, device
        self.p = np.array(weights, dtype=np.float64) / sum(weights)
        self.rng = np.random.default_rng(seed)

    def next(self):
        T = self.seq_len
        # With one file this is a single draw of start positions, the same windows as for a plain token file.
        picks = self.rng.choice(len(self.sources), self.batch_size, p=self.p) if len(self.sources) > 1 else \
            np.zeros(self.batch_size, dtype=np.int64)
        starts = np.empty(self.batch_size, dtype=np.int64)
        for i, tokens in enumerate(self.sources):
            mask = picks == i
            starts[mask] = self.rng.integers(0, len(tokens) - T - 1, int(mask.sum()))
        rows = [self.sources[i][s : s + T + 1] for i, s in zip(picks, starts)]
        batch = torch.from_numpy(np.stack(rows).astype(np.int64))
        if self.device.type == "cuda":
            batch = batch.pin_memory().to(self.device, non_blocking=True)
        return batch[:, :-1], batch[:, 1:]
