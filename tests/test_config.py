"""Tests for configuration loading and DeepSpeed config building."""

import tempfile
from pathlib import Path

import yaml

from src.utils.config import build_deepspeed_config, load_config


def test_load_config():
    """load_config should parse a YAML file into a dict."""
    cfg = {"model": {"name_or_path": "gpt2"}, "training": {"num_epochs": 1}}
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        yaml.dump(cfg, f)
        f.flush()
        loaded = load_config(f.name)

    assert loaded["model"]["name_or_path"] == "gpt2"
    assert loaded["training"]["num_epochs"] == 1


def test_build_deepspeed_config_bf16():
    """build_deepspeed_config should produce a valid DS config with bf16."""
    cfg = {
        "model": {"dtype": "bf16"},
        "training": {"per_device_batch_size": 4, "learning_rate": 1e-5},
        "tensor_parallel": {"autotp_size": 2},
        "zero": {"stage": 1},
    }
    ds_config = build_deepspeed_config(cfg)

    assert ds_config["bf16"]["enabled"] is True
    assert "fp16" not in ds_config
    assert ds_config["train_micro_batch_size_per_gpu"] == 4
    assert ds_config["tensor_parallel"]["autotp_size"] == 2
    assert ds_config["zero_optimization"]["stage"] == 1
    assert ds_config["optimizer"]["type"] == "AdamW"


def test_build_deepspeed_config_fp16():
    """build_deepspeed_config should produce fp16 config when specified."""
    cfg = {
        "model": {"dtype": "fp16"},
        "training": {"per_device_batch_size": 2},
        "tensor_parallel": {"autotp_size": 0},
        "zero": {"stage": 0},
    }
    ds_config = build_deepspeed_config(cfg)

    assert ds_config["fp16"]["enabled"] is True
    assert "bf16" not in ds_config


def test_build_deepspeed_config_no_tp():
    """When autotp_size is 0, tensor_parallel section should be absent."""
    cfg = {
        "model": {"dtype": "bf16"},
        "training": {},
        "tensor_parallel": {"autotp_size": 0},
        "zero": {"stage": 2},
    }
    ds_config = build_deepspeed_config(cfg)

    assert "tensor_parallel" not in ds_config
    assert ds_config["zero_optimization"]["stage"] == 2
