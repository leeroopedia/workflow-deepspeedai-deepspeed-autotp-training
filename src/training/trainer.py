"""
AutoTP training loop orchestration.

Implements the core training workflow:
  1. Load model and tokenizer
  2. Build DeepSpeed configuration with AutoTP settings
  3. Initialize the DeepSpeed engine (applies tensor-parallel sharding)
  4. Run the training loop with automatic TP communication
  5. Save checkpoints with gathered (full) weights

All tensor-parallel communication (allreduce for row-parallel layers, allgather
for column-parallel layers) is handled transparently by DeepSpeed.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
import deepspeed

from src.data.dataset import TextDataset, create_dataloader, load_training_data
from src.models.loader import load_model, load_tokenizer
from src.utils.config import build_deepspeed_config
from src.utils.distributed import get_rank, is_main_process

logger = logging.getLogger(__name__)


class AutoTPTrainer:
    """Orchestrates model training with DeepSpeed Automatic Tensor Parallelism.

    Args:
        config: Parsed YAML configuration dictionary.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.model_config = config.get("model", {})
        self.data_config = config.get("data", {})
        self.training_config = config.get("training", {})
        self.output_config = config.get("output", {})

        self.engine = None
        self.optimizer = None
        self.lr_scheduler = None
        self.tokenizer = None
        self.train_dataset = None

    def setup(self) -> None:
        """Initialize model, data, and the DeepSpeed engine.

        This is the main setup path that:
          - Loads the tokenizer and model (Step 1: Model Selection and Loading)
          - Builds the DeepSpeed config with AutoTP (Step 2: Configuration)
          - Calls ``deepspeed.initialize()`` (Step 3: Engine Initialization)
        """
        # Step 1: Model Selection and Loading
        model_name = self.model_config.get("name_or_path", "meta-llama/Llama-2-7b-hf")
        dtype = self.model_config.get("dtype", "bf16")

        self.tokenizer = load_tokenizer(
            model_name,
            max_length=self.data_config.get("max_length", 1024),
        )
        model = load_model(model_name, dtype=dtype)

        # Load training data
        self.train_dataset = load_training_data(
            dataset_name=self.data_config.get("dataset_name", "wikitext"),
            tokenizer=self.tokenizer,
            max_length=self.data_config.get("max_length", 1024),
            dataset_config=self.data_config.get("dataset_config"),
            split=self.data_config.get("split", "train"),
        )

        # Step 2: DeepSpeed Configuration with AutoTP
        ds_config = build_deepspeed_config(self.config)

        # Compute total training steps for scheduler
        batch_size = self.training_config.get("per_device_batch_size", 2)
        grad_accum = self.training_config.get("gradient_accumulation_steps", 1)
        tp_size = self.config.get("tensor_parallel", {}).get("autotp_size", 1)
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        dp_size = max(1, world_size // max(1, tp_size))

        steps_per_epoch = max(1, len(self.train_dataset) // (batch_size * dp_size * grad_accum))
        num_epochs = self.training_config.get("num_epochs", 3)
        total_steps = steps_per_epoch * num_epochs
        max_steps = self.training_config.get("max_steps", -1)
        if max_steps > 0:
            total_steps = max_steps

        ds_config["scheduler"]["params"]["total_num_steps"] = total_steps
        logger.info("Total training steps: %d (steps_per_epoch=%d)", total_steps, steps_per_epoch)

        # Step 3: Engine Initialization with AutoTP
        # deepspeed.initialize() detects the autotp_size in config, calls
        # set_autotp_mode(training=True), and replaces model linear layers
        # with LinearAllreduce (row-parallel) and LinearLayer (column-parallel).
        self.engine, self.optimizer, _, self.lr_scheduler = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            config=ds_config,
            training_data=self.train_dataset,
        )

        logger.info(
            "DeepSpeed engine initialized: TP size=%d, ZeRO stage=%s",
            tp_size,
            ds_config.get("zero_optimization", {}).get("stage", 0),
        )

    def train(self) -> Dict[str, float]:
        """Run the training loop (Step 4: Training with Tensor Parallelism).

        Returns:
            Dictionary with training metrics (``loss``, ``throughput``, etc.).
        """
        if self.engine is None:
            raise RuntimeError("Call setup() before train()")

        batch_size = self.training_config.get("per_device_batch_size", 2)
        num_epochs = self.training_config.get("num_epochs", 3)
        max_steps = self.training_config.get("max_steps", -1)
        logging_steps = self.training_config.get("logging_steps", 10)
        save_steps = self.training_config.get("save_steps", 500)
        checkpoint_dir = self.output_config.get("checkpoint_dir", "./checkpoints")

        dataloader = create_dataloader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )

        device = self.engine.device
        global_step = 0
        total_loss = 0.0
        start_time = time.time()

        logger.info("Starting training: %d epochs, batch_size=%d", num_epochs, batch_size)

        for epoch in range(num_epochs):
            self.engine.train()
            epoch_loss = 0.0
            epoch_steps = 0

            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                # Forward pass — TP communication happens automatically
                outputs = self.engine(input_ids=input_ids, labels=labels)
                loss = outputs.loss

                # Backward pass — gradient sync across TP and DP groups
                self.engine.backward(loss)

                # Optimizer step — gathers TP-partitioned params, updates, re-partitions
                self.engine.step()

                step_loss = loss.item()
                epoch_loss += step_loss
                total_loss += step_loss
                epoch_steps += 1
                global_step += 1

                # Logging
                if global_step % logging_steps == 0 and is_main_process():
                    elapsed = time.time() - start_time
                    avg_loss = total_loss / global_step
                    samples_per_sec = (global_step * batch_size) / elapsed
                    logger.info(
                        "Step %d | Loss: %.4f | Avg Loss: %.4f | Samples/s: %.1f",
                        global_step,
                        step_loss,
                        avg_loss,
                        samples_per_sec,
                    )

                # Checkpoint saving
                if save_steps > 0 and global_step % save_steps == 0:
                    self._save_checkpoint(checkpoint_dir, tag=f"step-{global_step}")

                if 0 < max_steps <= global_step:
                    break

            if is_main_process():
                avg_epoch_loss = epoch_loss / max(1, epoch_steps)
                logger.info("Epoch %d/%d completed | Avg Loss: %.4f", epoch + 1, num_epochs, avg_epoch_loss)

            if 0 < max_steps <= global_step:
                logger.info("Reached max_steps=%d, stopping.", max_steps)
                break

        # Final checkpoint
        self._save_checkpoint(checkpoint_dir, tag="final")

        elapsed = time.time() - start_time
        metrics = {
            "total_steps": global_step,
            "avg_loss": total_loss / max(1, global_step),
            "total_time_sec": elapsed,
            "samples_per_sec": (global_step * batch_size) / elapsed if elapsed > 0 else 0,
        }

        if is_main_process():
            logger.info("Training complete: %s", metrics)

        return metrics

    def _save_checkpoint(self, save_dir: str, tag: str) -> None:
        """Save a DeepSpeed checkpoint (Step 5: Model Saving and Deployment).

        With ``gather_16bit_weights_on_model_save`` enabled in the config,
        the engine gathers tensor-parallel weight shards back into full
        weights before saving.

        Args:
            save_dir: Directory to write checkpoint files.
            tag: Checkpoint identifier (e.g. ``"step-500"`` or ``"final"``).
        """
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        self.engine.save_checkpoint(save_dir, tag=tag)
        if is_main_process():
            logger.info("Saved checkpoint: %s/%s", save_dir, tag)

    def save_hf_model(self, output_dir: str) -> None:
        """Save the model in HuggingFace format for deployment.

        This gathers TP-partitioned weights and saves a standard HuggingFace
        model that can be loaded without DeepSpeed or tensor parallelism.

        Args:
            output_dir: Output directory path.
        """
        if is_main_process():
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            # Access the unwrapped module
            model = self.engine.module
            model.save_pretrained(output_dir)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(output_dir)
            logger.info("Saved HuggingFace model to %s", output_dir)
