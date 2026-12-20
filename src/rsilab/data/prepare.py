"""Streaming Hugging Face dataset preparation into fast uint16 binary memmap shards."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm


@dataclass(frozen=True)
class DatasetRecipe:
    name: str
    hf_path: str
    hf_name: str | None
    split: str
    text_field: str
    description: str


RECIPES: dict[str, DatasetRecipe] = {
    "tinystories": DatasetRecipe(
        name="tinystories",
        hf_path="roneneldan/TinyStories",
        hf_name=None,
        split="train",
        text_field="text",
        description="TinyStories (~470M tokens) — ultra-fast sanity check for grammar & coherence.",
    ),
    "fineweb-edu": DatasetRecipe(
        name="fineweb-edu",
        hf_path="HuggingFaceFW/fineweb-edu",
        hf_name="sample-10BT",
        split="train",
        text_field="text",
        description="FineWeb-Edu 10BT sample — gold standard for iso-FLOPs perplexity benchmarks.",
    ),
    "smollm-cosmopedia": DatasetRecipe(
        name="smollm-cosmopedia",
        hf_path="HuggingFaceTB/smollm-corpus",
        hf_name="cosmopedia-v2",
        split="train",
        text_field="text",
        description="SmolLM Cosmopedia-v2 — clean synthetic textbooks & reasoning prose.",
    ),
    "smollm-python": DatasetRecipe(
        name="smollm-python",
        hf_path="HuggingFaceTB/smollm-corpus",
        hf_name="python-edu",
        split="train",
        text_field="text",
        description="SmolLM Python-Edu — clean educational Python code (great for Diffusion/Patching).",
    ),
}


def prepare_memmap_dataset(
    recipe_name: str,
    output_dir: str | Path,
    max_tokens: int = 50_000_000,
    val_tokens: int = 1_000_000,
    tokenizer_name: str = "gpt2",
    flush_chunk_tokens: int = 1_000_000,
) -> Path:
    """Stream documents from Hugging Face, tokenize with tiktoken, and write train.bin / val.bin."""
    if recipe_name not in RECIPES:
        available = ", ".join(sorted(RECIPES))
        raise KeyError(f"Unknown dataset recipe '{recipe_name}'. Available: [{available}]")

    recipe = RECIPES[recipe_name]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    enc = tiktoken.get_encoding(tokenizer_name)
    eot = enc.eot_token
    if enc.n_vocab > np.iinfo(np.uint16).max:
        dtype = np.uint32
        dtype_name = "uint32"
    else:
        dtype = np.uint16
        dtype_name = "uint16"

    val_path = out_dir / "val.bin"
    train_path = out_dir / "train.bin"

    ds = load_dataset(
        recipe.hf_path,
        name=recipe.hf_name,
        split=recipe.split,
        streaming=True,
    )

    total_target = max_tokens + val_tokens
    val_written = 0
    train_written = 0
    buf: list[int] = []

    with (
        val_path.open("wb") as f_val,
        train_path.open("wb") as f_train,
        tqdm(total=total_target, unit="tok", unit_scale=True, desc=f"Preparing {recipe_name}") as pbar,
    ):
        def flush_buffer() -> None:
            nonlocal val_written, train_written, buf
            if not buf:
                return
            arr = np.asarray(buf, dtype=dtype)
            buf = []

            if val_written < val_tokens:
                need_val = val_tokens - val_written
                val_slice = arr[:need_val]
                f_val.write(val_slice.tobytes())
                val_written += len(val_slice)
                rem = arr[need_val:]
            else:
                rem = arr

            if len(rem) > 0 and train_written < max_tokens:
                need_train = max_tokens - train_written
                train_slice = rem[:need_train]
                f_train.write(train_slice.tobytes())
                train_written += len(train_slice)

        for row in ds:
            text = row.get(recipe.text_field, "")
            if not text:
                continue
            toks = enc.encode_ordinary(text)
            toks.append(eot)
            buf.extend(toks)
            pbar.update(len(toks))

            if len(buf) >= flush_chunk_tokens:
                flush_buffer()
                if train_written >= max_tokens and val_written >= val_tokens:
                    break

        flush_buffer()

    vocab_padded = ((enc.n_vocab + 63) // 64) * 64
    meta = {
        "recipe": recipe_name,
        "hf_path": recipe.hf_path,
        "hf_name": recipe.hf_name,
        "tokenizer": tokenizer_name,
        "raw_vocab_size": enc.n_vocab,
        "vocab_size": vocab_padded,
        "eot_token": eot,
        "dtype": dtype_name,
        "train_tokens": train_written,
        "val_tokens": val_written,
    }
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return out_dir
