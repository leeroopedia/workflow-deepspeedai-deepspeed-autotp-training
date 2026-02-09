"""
Configuration utilities for loading YAML configs and building DeepSpeed config dicts.

Handles merging of default config with experiment-specific overrides and
translating simplified YAML parameters into the DeepSpeed JSON config format.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the config file is not valid YAML.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        config = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)
    return config


def build_deepspeed_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Build a DeepSpeed-compatible JSON config from our YAML config.

    Translates the simplified YAML config format into the DeepSpeed engine
    configuration dictionary, including AutoTP, ZeRO, optimizer, and scheduler
    settings.

    Args:
        config: Parsed YAML configuration dictionary.

    Returns:
        DeepSpeed configuration dictionary ready for ``deepspeed.initialize()``.
    """
    training = config.get("training", {})
    tp = config.get("tensor_parallel", {})
    zero = config.get("zero", {})
    model_cfg = config.get("model", {})

    dtype = model_cfg.get("dtype", "bf16")

    ds_config: Dict[str, Any] = {
        "train_micro_batch_size_per_gpu": training.get("per_device_batch_size", 2),
        "gradient_accumulation_steps": training.get("gradient_accumulation_steps", 1),
        "steps_per_print": training.get("logging_steps", 10),
    }

    # Precision
    if dtype == "fp16":
        ds_config["fp16"] = {"enabled": True, "loss_scale": 0, "initial_scale_power": 16}
    elif dtype == "bf16":
        ds_config["bf16"] = {"enabled": True}

    # Tensor parallelism
    autotp_size = tp.get("autotp_size", 0)
    if autotp_size > 0:
        ds_config["tensor_parallel"] = {
            "autotp_size": autotp_size,
            "tp_overlap_comm": tp.get("overlap_comm", False),
        }

    # ZeRO optimization
    zero_stage = zero.get("stage", 1)
    ds_config["zero_optimization"] = {
        "stage": zero_stage,
        "allgather_partitions": zero.get("allgather_partitions", True),
        "reduce_scatter": zero.get("reduce_scatter", True),
    }
    if zero_stage >= 2:
        ds_config["zero_optimization"]["overlap_comm"] = zero.get("overlap_comm", True)
    if zero_stage == 3:
        ds_config["zero_optimization"]["stage3_gather_16bit_weights_on_model_save"] = True

    # Always gather weights on save for AutoTP checkpointing
    if autotp_size > 0:
        ds_config["zero_optimization"]["stage3_gather_16bit_weights_on_model_save"] = True

    # Optimizer
    ds_config["optimizer"] = {
        "type": "AdamW",
        "params": {
            "lr": training.get("learning_rate", 2e-5),
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": training.get("weight_decay", 0.01),
        },
    }

    # LR scheduler
    warmup_steps = training.get("warmup_steps", 100)
    ds_config["scheduler"] = {
        "type": "WarmupDecayLR",
        "params": {
            "warmup_min_lr": 0,
            "warmup_max_lr": training.get("learning_rate", 2e-5),
            "warmup_num_steps": warmup_steps,
            "total_num_steps": training.get("max_steps", 10000),
        },
    }

    # Wall-clock breakdown for profiling
    ds_config["wall_clock_breakdown"] = False

    logger.info(
        "Built DeepSpeed config: autotp_size=%d, zero_stage=%d, dtype=%s",
        autotp_size,
        zero_stage,
        dtype,
    )
    return ds_config
