#!/usr/bin/env python3
"""
Validate that the environment is correctly set up for AutoTP training.

Checks Python packages, GPU availability, NCCL support, and runs a minimal
tensor-parallel initialization test.

Usage:
    python scripts/validate_setup.py
    deepspeed --num_gpus=2 scripts/validate_setup.py --test-tp
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def check_packages() -> bool:
    """Verify required packages are installed."""
    ok = True
    packages = {
        "torch": "torch",
        "deepspeed": "deepspeed",
        "transformers": "transformers",
        "datasets": "datasets",
        "yaml": "pyyaml",
    }
    for import_name, pip_name in packages.items():
        try:
            mod = __import__(import_name)
            version = getattr(mod, "__version__", "unknown")
            logger.info("[OK] %s == %s", pip_name, version)
        except ImportError:
            logger.error("[FAIL] %s not installed. Run: pip install %s", pip_name, pip_name)
            ok = False
    return ok


def check_gpu() -> bool:
    """Check GPU availability and CUDA support."""
    import torch

    if not torch.cuda.is_available():
        logger.error("[FAIL] CUDA not available. AutoTP requires GPUs.")
        return False

    num_gpus = torch.cuda.device_count()
    logger.info("[OK] %d GPU(s) detected", num_gpus)

    for i in range(num_gpus):
        name = torch.cuda.get_device_name(i)
        mem = torch.cuda.get_device_properties(i).total_mem / 1e9
        logger.info("  GPU %d: %s (%.1f GB)", i, name, mem)

    if num_gpus < 2:
        logger.warning(
            "[WARN] Only %d GPU detected. AutoTP requires at least 2 GPUs.",
            num_gpus,
        )

    return True


def check_nccl() -> bool:
    """Check NCCL backend support."""
    import torch.distributed as dist

    if not dist.is_nccl_available():
        logger.error("[FAIL] NCCL backend not available.")
        return False

    logger.info("[OK] NCCL backend available")
    return True


def check_deepspeed_ops() -> None:
    """Run DeepSpeed environment report."""
    try:
        from deepspeed.env_report import main as ds_report
        logger.info("DeepSpeed environment report:")
        ds_report()
    except Exception as e:
        logger.warning("Could not run DeepSpeed env report: %s", e)


def test_tp_init() -> bool:
    """Run a minimal AutoTP initialization test (requires deepspeed launcher)."""
    import torch
    import deepspeed

    logger.info("Testing minimal AutoTP initialization...")

    # Simple 2-layer model
    model = torch.nn.Sequential(
        torch.nn.Linear(256, 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, 256),
    )

    ds_config = {
        "train_micro_batch_size_per_gpu": 1,
        "tensor_parallel": {"autotp_size": torch.cuda.device_count()},
        "zero_optimization": {"stage": 0},
        "optimizer": {"type": "Adam", "params": {"lr": 1e-4}},
    }

    try:
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            config=ds_config,
        )
        # Run a quick forward pass
        x = torch.randn(2, 256, device=engine.device)
        out = engine(x)
        logger.info("[OK] AutoTP init test passed. Output shape: %s", out.shape)
        return True
    except Exception as e:
        logger.error("[FAIL] AutoTP init test failed: %s", e)
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-tp",
        action="store_true",
        help="Run a minimal tensor parallelism test (requires deepspeed launcher)",
    )
    parser.add_argument("--local_rank", type=int, default=-1, help=argparse.SUPPRESS)
    args = parser.parse_args()

    logger.info("=== AutoTP Training Environment Validation ===\n")

    all_ok = True
    all_ok &= check_packages()
    all_ok &= check_gpu()
    all_ok &= check_nccl()
    check_deepspeed_ops()

    if args.test_tp:
        all_ok &= test_tp_init()

    if all_ok:
        logger.info("\n[PASS] Environment is ready for AutoTP training.")
    else:
        logger.error("\n[FAIL] Some checks failed. See messages above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
