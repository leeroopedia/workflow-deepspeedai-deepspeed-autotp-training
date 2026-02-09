#!/usr/bin/env python3
"""
Export a DeepSpeed AutoTP checkpoint to HuggingFace format.

Loads a DeepSpeed checkpoint (which may contain TP-sharded weights) and
saves it as a standard HuggingFace model for single-GPU inference or
further fine-tuning.

Usage:
    python scripts/export_model.py \\
        --checkpoint-dir ./checkpoints \\
        --tag final \\
        --model-name meta-llama/Llama-2-7b-hf \\
        --output-dir ./exported_model
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        required=True,
        help="Path to DeepSpeed checkpoint directory",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="final",
        help="Checkpoint tag to load (default: final)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Original HuggingFace model name (for config and tokenizer)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for the exported HuggingFace model",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["fp16", "bf16", "fp32"],
        help="Model dtype (default: bf16)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint_path = Path(args.checkpoint_dir) / args.tag
    if not checkpoint_path.exists():
        logger.error("Checkpoint not found: %s", checkpoint_path)
        sys.exit(1)

    import torch
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    logger.info("Loading model config from %s", args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
    )

    # Try loading with DeepSpeed's utility for ZeRO checkpoints
    try:
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

        logger.info("Loading state dict from DeepSpeed checkpoint: %s", args.checkpoint_dir)
        state_dict = get_fp32_state_dict_from_zero_checkpoint(
            args.checkpoint_dir,
            tag=args.tag,
        )
        model.load_state_dict(state_dict, strict=False)
        logger.info("Loaded state dict from DeepSpeed checkpoint")
    except Exception as e:
        logger.warning("Could not use DeepSpeed checkpoint loader: %s", e)
        logger.info("Attempting direct state_dict load...")
        state_dict_path = checkpoint_path / "mp_rank_00_model_states.pt"
        if state_dict_path.exists():
            checkpoint = torch.load(state_dict_path, map_location="cpu")
            if "module" in checkpoint:
                model.load_state_dict(checkpoint["module"], strict=False)
            else:
                model.load_state_dict(checkpoint, strict=False)
        else:
            logger.error("No loadable state dict found in %s", checkpoint_path)
            sys.exit(1)

    # Save in HuggingFace format
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Saving model to %s", output_dir)
    model.save_pretrained(output_dir)

    # Save tokenizer too
    logger.info("Saving tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.save_pretrained(output_dir)

    logger.info("Export complete: %s", output_dir)


if __name__ == "__main__":
    main()
