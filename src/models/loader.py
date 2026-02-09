"""
Model loading utilities for AutoTP training.

Loads HuggingFace transformer models and tokenizers, applying the correct
dtype and configuration for tensor-parallel training with DeepSpeed.
"""

import logging
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

logger = logging.getLogger(__name__)

# Architectures known to work well with DeepSpeed AutoTP
SUPPORTED_ARCHITECTURES = [
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "PhiForCausalLM",
    "Phi3ForCausalLM",
    "GPTNeoXForCausalLM",
    "MixtralForCausalLM",
    "Qwen2ForCausalLM",
    "BloomForCausalLM",
]


def _resolve_dtype(dtype_str: str) -> torch.dtype:
    """Convert a string dtype name to a ``torch.dtype``.

    Args:
        dtype_str: One of ``"fp16"``, ``"bf16"``, ``"fp32"``.

    Returns:
        Corresponding ``torch.dtype``.
    """
    mapping = {
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if dtype_str not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_str}'. Choose from: {list(mapping.keys())}")
    return mapping[dtype_str]


def load_model(
    name_or_path: str,
    dtype: str = "bf16",
    trust_remote_code: bool = False,
) -> PreTrainedModel:
    """Load a HuggingFace causal language model for AutoTP training.

    The model is loaded in the specified precision. DeepSpeed AutoTP will
    handle weight sharding during ``deepspeed.initialize()``, so the model
    is returned with full (unsharded) weights.

    Args:
        name_or_path: HuggingFace model identifier or local path.
        dtype: Model precision — ``"fp16"``, ``"bf16"``, or ``"fp32"``.
        trust_remote_code: Whether to trust remote code in the model repo.

    Returns:
        The loaded ``PreTrainedModel`` in the specified dtype.
    """
    torch_dtype = _resolve_dtype(dtype)
    logger.info("Loading model '%s' with dtype=%s", name_or_path, dtype)

    model = AutoModelForCausalLM.from_pretrained(
        name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )

    arch = model.config.architectures[0] if model.config.architectures else "Unknown"
    if arch not in SUPPORTED_ARCHITECTURES:
        logger.warning(
            "Model architecture '%s' is not in the known-supported list for AutoTP. "
            "It may still work if it follows standard transformer patterns (QKV + MLP).",
            arch,
        )

    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info("Loaded model: arch=%s, params=%.1fM", arch, num_params)
    return model


def load_tokenizer(
    name_or_path: str,
    max_length: Optional[int] = None,
    trust_remote_code: bool = False,
) -> PreTrainedTokenizer:
    """Load a tokenizer matching the model.

    Args:
        name_or_path: HuggingFace model identifier or local path.
        max_length: Override the tokenizer's ``model_max_length``.
        trust_remote_code: Whether to trust remote code.

    Returns:
        Configured tokenizer with padding token set.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        name_or_path,
        trust_remote_code=trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Set pad_token to eos_token (%s)", tokenizer.eos_token)

    if max_length is not None:
        tokenizer.model_max_length = max_length

    return tokenizer
