"""
Distributed training utilities for DeepSpeed AutoTP workflows.

Provides helpers for initializing distributed process groups, querying rank
and world-size information, and synchronizing data across tensor-parallel groups.
"""

import logging
import os
from typing import Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def setup_distributed(backend: str = "nccl") -> None:
    """Initialize the distributed process group if not already initialized.

    DeepSpeed normally handles this internally during ``deepspeed.initialize()``,
    but this function is useful for any pre-initialization work (e.g. data
    downloading on rank 0).

    Args:
        backend: Communication backend. ``"nccl"`` for GPU training.
    """
    if dist.is_initialized():
        logger.debug("Distributed already initialized, skipping.")
        return

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    dist.init_process_group(backend=backend)
    logger.info(
        "Distributed initialized: rank=%d, world_size=%d, local_rank=%d",
        dist.get_rank(),
        dist.get_world_size(),
        local_rank,
    )


def get_rank() -> int:
    """Return the current process rank, or 0 if not distributed."""
    if dist.is_initialized():
        return dist.get_rank()
    return 0


def get_world_size() -> int:
    """Return the distributed world size, or 1 if not distributed."""
    if dist.is_initialized():
        return dist.get_world_size()
    return 1


def get_local_rank() -> int:
    """Return the local rank from the environment, defaulting to 0."""
    return int(os.environ.get("LOCAL_RANK", 0))


def is_main_process() -> bool:
    """Check whether the current process is rank 0."""
    return get_rank() == 0


def broadcast_tensor(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    """Broadcast a tensor from ``src`` to all ranks.

    Args:
        tensor: Tensor to broadcast (must already be on the correct device).
        src: Source rank.

    Returns:
        The broadcasted tensor.
    """
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.broadcast(tensor, src=src)
    return tensor
