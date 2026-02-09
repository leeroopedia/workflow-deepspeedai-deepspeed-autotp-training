#!/usr/bin/env python3
"""
Train a HuggingFace transformer model with DeepSpeed Automatic Tensor Parallelism.

AutoTP automatically detects and partitions model layers across GPUs for
tensor-parallel training — no manual sharding code required.

Usage:
    # 2-GPU training with default config
    deepspeed --num_gpus=2 scripts/train.py --config config/default.yaml

    # 4-GPU training with experiment config
    deepspeed --num_gpus=4 scripts/train.py --config config/experiments/llama2_7b_tp4.yaml

    # Override specific parameters
    deepspeed --num_gpus=2 scripts/train.py \\
        --config config/default.yaml \\
        --model meta-llama/Llama-2-7b-hf \\
        --tp-size 2 \\
        --batch-size 4 \\
        --epochs 1
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.training.trainer import AutoTPTrainer
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model name or path",
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=None,
        help="Override AutoTP size (number of GPUs per TP group)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override per-device training batch size",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override max training steps (-1 for unlimited)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory",
    )
    parser.add_argument(
        "--save-hf",
        action="store_true",
        help="Save model in HuggingFace format after training",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank (set automatically by deepspeed launcher)",
    )
    return parser.parse_args()


def apply_overrides(config: dict, args: argparse.Namespace) -> dict:
    """Apply CLI argument overrides to the loaded config."""
    if args.model is not None:
        config.setdefault("model", {})["name_or_path"] = args.model
    if args.tp_size is not None:
        config.setdefault("tensor_parallel", {})["autotp_size"] = args.tp_size
    if args.batch_size is not None:
        config.setdefault("training", {})["per_device_batch_size"] = args.batch_size
    if args.epochs is not None:
        config.setdefault("training", {})["num_epochs"] = args.epochs
    if args.max_steps is not None:
        config.setdefault("training", {})["max_steps"] = args.max_steps
    if args.lr is not None:
        config.setdefault("training", {})["learning_rate"] = args.lr
    if args.output_dir is not None:
        config.setdefault("output", {})["dir"] = args.output_dir
        config.setdefault("output", {})["checkpoint_dir"] = str(
            Path(args.output_dir) / "checkpoints"
        )
    return config


def main() -> None:
    args = parse_args()

    logger.info("Loading config from %s", args.config)
    config = load_config(args.config)
    config = apply_overrides(config, args)

    tp_size = config.get("tensor_parallel", {}).get("autotp_size", 0)
    model_name = config.get("model", {}).get("name_or_path", "unknown")
    logger.info("AutoTP Training: model=%s, tp_size=%d", model_name, tp_size)

    trainer = AutoTPTrainer(config)
    trainer.setup()

    metrics = trainer.train()
    logger.info("Final metrics: %s", metrics)

    if args.save_hf:
        output_dir = config.get("output", {}).get("dir", "./outputs")
        hf_dir = str(Path(output_dir) / "hf_model")
        trainer.save_hf_model(hf_dir)

    logger.info("Done.")


if __name__ == "__main__":
    main()
