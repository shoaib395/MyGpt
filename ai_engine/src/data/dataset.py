"""Memory-mapped token dataset and PyTorch DataLoader helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


def write_tokenized_bin(
    jsonl_path: str | Path,
    output_bin_path: str | Path,
    tokenizer,
    *,
    eos_token_id: int | None = None,
    text_key: str = "text",
    dtype_name: str = "uint16",
) -> int:
    """Encode a JSONL corpus into a flat binary token file for memory-mapped training."""
    import numpy as np

    in_path = Path(jsonl_path)
    out_path = Path(output_bin_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eos_id = eos_token_id if eos_token_id is not None else tokenizer.eos_id
    all_ids: list[int] = []

    with in_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get(text_key, "")
            if not text:
                continue
            ids = tokenizer.encode(text, add_bos=False, add_eos=False)
            if ids:
                all_ids.extend(ids)
                if eos_id is not None:
                    all_ids.append(eos_id)

    arr = np.asarray(all_ids, dtype=np.dtype(dtype_name))
    arr.tofile(out_path)
    return int(arr.size)


class PackedTokenDataset:
    """Slice contiguous ``context_length`` chunks from a memory-mapped ``.bin`` file."""

    def __init__(
        self,
        bin_path: str | Path,
        context_length: int,
        dtype_name: str = "uint16",
    ) -> None:
        import numpy as np

        self.bin_path = Path(bin_path)
        if not self.bin_path.is_file():
            raise FileNotFoundError(f"Token binary file not found: {self.bin_path}")
        if context_length <= 0:
            raise ValueError("context_length must be positive")

        self.context_length = context_length
        self.dtype = np.dtype(dtype_name)
        self.data = np.memmap(self.bin_path, dtype=self.dtype, mode="r")
        self.num_samples = max(0, (len(self.data) - 1) // self.context_length)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        import numpy as np
        import torch

        if idx < 0 or idx >= self.num_samples:
            raise IndexError(f"Index {idx} out of range for dataset of length {self.num_samples}")

        start = idx * self.context_length
        end = start + self.context_length + 1
        chunk = np.asarray(self.data[start:end], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1].copy())
        y = torch.from_numpy(chunk[1:].copy())
        return x, y


def create_dataloader(
    bin_path: str | Path,
    context_length: int,
    batch_size: int,
    *,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
):
    """Create a PyTorch DataLoader over a memory-mapped token file."""
    from torch.utils.data import DataLoader

    dataset = PackedTokenDataset(bin_path=bin_path, context_length=context_length)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
