"""
Dataset loading and preprocessing for causal language model training.

Supports loading datasets from HuggingFace Hub or local files, tokenizing
them for causal LM training, and creating data loaders compatible with
DeepSpeed's distributed sampler.
"""

import logging
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


class TextDataset(Dataset):
    """A tokenized text dataset for causal language modeling.

    Concatenates and chunks tokenized text into fixed-length sequences suitable
    for autoregressive training. Labels are a shifted copy of input_ids (the
    standard causal LM setup).

    Args:
        encodings: Dictionary with an ``"input_ids"`` key containing a flat
            tensor of token IDs.
        max_length: Sequence length for each training example.
    """

    def __init__(self, encodings: Dict[str, torch.Tensor], max_length: int) -> None:
        self.input_ids = encodings["input_ids"]
        self.max_length = max_length

        # Trim to an exact multiple of max_length
        num_tokens = (len(self.input_ids) // max_length) * max_length
        self.input_ids = self.input_ids[:num_tokens].view(-1, max_length)
        logger.info(
            "Created TextDataset: %d examples of length %d (%d tokens total)",
            len(self.input_ids),
            max_length,
            num_tokens,
        )

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        input_ids = self.input_ids[idx]
        return {
            "input_ids": input_ids,
            "labels": input_ids.clone(),
        }


def load_training_data(
    dataset_name: str,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 1024,
    dataset_config: Optional[str] = None,
    split: str = "train",
) -> TextDataset:
    """Load and tokenize a dataset for causal LM training.

    Downloads the dataset from HuggingFace Hub, concatenates all text,
    tokenizes it, and chunks into fixed-length sequences.

    Args:
        dataset_name: HuggingFace dataset identifier (e.g. ``"wikitext"``).
        tokenizer: Tokenizer to encode the text.
        max_length: Sequence length for each training example.
        dataset_config: Dataset configuration name (e.g. ``"wikitext-2-raw-v1"``).
        split: Dataset split to load.

    Returns:
        A :class:`TextDataset` ready for training.
    """
    from datasets import load_dataset

    logger.info("Loading dataset '%s' (config=%s, split=%s)", dataset_name, dataset_config, split)
    dataset = load_dataset(dataset_name, dataset_config, split=split)

    # Determine the text column
    text_column = "text"
    if text_column not in dataset.column_names:
        text_column = dataset.column_names[0]
        logger.info("Using column '%s' as text column", text_column)

    # Concatenate all text and tokenize
    texts = [t for t in dataset[text_column] if t and t.strip()]
    full_text = "\n\n".join(texts)
    logger.info("Tokenizing %d characters of text...", len(full_text))

    encodings = tokenizer(
        full_text,
        return_tensors="pt",
        truncation=False,
    )
    # Flatten batch dimension: shape [1, N] -> [N]
    encodings["input_ids"] = encodings["input_ids"].squeeze(0)

    return TextDataset(encodings, max_length=max_length)


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> DataLoader:
    """Create a standard DataLoader for the given dataset.

    When using DeepSpeed, this loader will be wrapped with a distributed sampler
    automatically if ``training_data`` is passed to ``deepspeed.initialize()``.

    Args:
        dataset: The training dataset.
        batch_size: Per-device batch size.
        shuffle: Whether to shuffle the data.
        num_workers: Number of data loading workers.
        pin_memory: Whether to pin memory for faster GPU transfer.

    Returns:
        A ``DataLoader`` instance.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
