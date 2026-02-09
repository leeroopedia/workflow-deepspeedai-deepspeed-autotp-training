# DeepSpeed AutoTP Training

> Train HuggingFace transformer models across multiple GPUs using automatic tensor parallelism — no manual model sharding required.

## Overview

### What is this?

This project provides a ready-to-use training pipeline for large language models using [DeepSpeed](https://github.com/deepspeedai/DeepSpeed)'s Automatic Tensor Parallelism (AutoTP). AutoTP splits individual model layers (attention heads, MLP blocks) across multiple GPUs so each GPU computes a portion of every layer, then synchronizes results automatically. You get multi-GPU parallelism without writing any custom sharding code.

### Why use this?

Training large transformer models on a single GPU often hits memory limits. Data parallelism replicates the full model on each GPU, which doesn't help if the model itself is too large. Tensor parallelism solves this by splitting the model's layers across GPUs, reducing per-GPU memory requirements for both parameters and activations. AutoTP makes this accessible by automatically detecting which layers can be split and applying the correct partitioning strategy — column-wise for QKV projections and MLP up-projections, row-wise for output projections and MLP down-projections.

### When to use this?

Use this workflow when:

- Your model is too large for data parallelism alone (per-GPU memory is the bottleneck)
- You have 2+ GPUs on a single node with high-bandwidth interconnect (NVLink/NVSwitch)
- You want tensor parallelism without modifying model code
- You're training HuggingFace models (LLaMA, Mistral, Phi, GPT-NeoX, Mixtral, etc.)

**Example use cases:**

- Fine-tuning LLaMA-2 7B/13B on a 4-GPU node with 2-way or 4-way tensor parallelism
- Pre-training or continued pre-training of models that exceed single-GPU VRAM
- Combining tensor parallelism with ZeRO Stage 1 for maximum memory efficiency

---

## Quick Start

### Prerequisites

- Python 3.10+
- 2+ NVIDIA GPUs with CUDA 11.8+ (NVLink recommended for inter-GPU communication)
- PyTorch 2.0+
- DeepSpeed 0.16+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-deepspeedai-deepspeed-autotp-training.git
cd workflow-deepspeedai-deepspeed-autotp-training
pip install -r requirements.txt
```

### Validate your environment

```bash
python scripts/validate_setup.py
```

### Basic Usage

```bash
# Train with 2-GPU tensor parallelism using the default config
deepspeed --num_gpus=2 scripts/train.py --config config/default.yaml

# Train with 4-GPU tensor parallelism
deepspeed --num_gpus=4 scripts/train.py \
    --config config/experiments/llama2_7b_tp4.yaml

# Override parameters from the command line
deepspeed --num_gpus=2 scripts/train.py \
    --config config/default.yaml \
    --model meta-llama/Llama-2-7b-hf \
    --tp-size 2 \
    --batch-size 4 \
    --epochs 1
```

---

## Project Structure

```
workflow-deepspeedai-deepspeed-autotp-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml               # Default training configuration
│   └── experiments/
│       └── llama2_7b_tp4.yaml     # LLaMA-2 7B with 4-way TP
├── src/
│   ├── data/
│   │   └── dataset.py             # Dataset loading and tokenization
│   ├── models/
│   │   └── loader.py              # Model and tokenizer loading
│   ├── training/
│   │   └── trainer.py             # AutoTP training loop orchestration
│   └── utils/
│       ├── config.py              # YAML config → DeepSpeed config translation
│       └── distributed.py         # Distributed training helpers
├── scripts/
│   ├── train.py                   # Main training entry point
│   ├── validate_setup.py          # Environment validation
│   └── export_model.py            # Checkpoint → HuggingFace model export
└── tests/
    └── test_config.py             # Configuration unit tests
```

**Why this structure?** The layout follows standard ML training project conventions: `config/` separates hyperparameters from code, `src/` groups code by responsibility (data, models, training, utils), `scripts/` provides clear entry points, and `tests/` enables verification. This makes it straightforward to add new model configs, swap datasets, or extend the training loop.

---

## Configuration

Training is configured through YAML files in `config/`. The YAML format is translated into DeepSpeed's JSON config automatically.

### Key Parameters

| Parameter | Config Path | Description | Default |
|-----------|-------------|-------------|---------|
| `model.name_or_path` | `model.name_or_path` | HuggingFace model identifier or local path | `meta-llama/Llama-2-7b-hf` |
| `model.dtype` | `model.dtype` | Training precision (`bf16`, `fp16`, `fp32`) | `bf16` |
| `tensor_parallel.autotp_size` | `tensor_parallel.autotp_size` | Number of GPUs per TP group | `2` |
| `zero.stage` | `zero.stage` | ZeRO optimization stage (0, 1, 2, or 3) | `1` |
| `training.per_device_batch_size` | `training.per_device_batch_size` | Micro-batch size per GPU | `2` |
| `training.gradient_accumulation_steps` | `training.gradient_accumulation_steps` | Gradient accumulation steps | `4` |
| `training.learning_rate` | `training.learning_rate` | Peak learning rate | `2e-5` |
| `training.num_epochs` | `training.num_epochs` | Number of training epochs | `3` |
| `data.dataset_name` | `data.dataset_name` | HuggingFace dataset identifier | `wikitext` |
| `data.max_length` | `data.max_length` | Sequence length for tokenization | `1024` |

### Batch Size Calculation

With tensor parallelism, the effective global batch size is:

```
global_batch = per_device_batch × (num_gpus ÷ tp_size) × gradient_accumulation_steps
```

For example, with 4 GPUs, tp_size=2, batch_size=4, grad_accum=8:
```
global_batch = 4 × (4 ÷ 2) × 8 = 64
```

---

## Detailed Usage

### Step-by-Step Workflow

The training process follows five steps, mapped directly to DeepSpeed's AutoTP APIs:

**1. Model Selection and Loading** — A HuggingFace transformer model is loaded with `AutoModelForCausalLM.from_pretrained()`. AutoTP supports models with standard transformer patterns (self-attention + MLP). The model is loaded with full (unsharded) weights.

**2. DeepSpeed Configuration** — The YAML config is translated into a DeepSpeed config dict with the `tensor_parallel.autotp_size` field set. ZeRO Stage 1 is typically used alongside AutoTP for additional memory savings.

**3. Engine Initialization** — `deepspeed.initialize()` detects the AutoTP configuration, calls `set_autotp_mode(training=True)`, analyzes the model architecture, and replaces standard `nn.Linear` layers with tensor-parallel variants (`LinearAllreduce` for row-parallel, `LinearLayer` for column-parallel). Communication groups are established automatically.

**4. Training Loop** — Standard forward/backward/step loop. All tensor-parallel communication (allreduce after row-parallel layers, allgather for column-parallel inputs) happens transparently inside the replaced layers.

**5. Model Saving** — `engine.save_checkpoint()` gathers TP-sharded weights back into full weights before saving. The checkpoint is in standard format, loadable without tensor parallelism.

### Advanced Options

```bash
# Use a custom experiment config
deepspeed --num_gpus=4 scripts/train.py \
    --config config/experiments/llama2_7b_tp4.yaml \
    --save-hf

# Export a checkpoint to HuggingFace format
python scripts/export_model.py \
    --checkpoint-dir ./checkpoints \
    --tag final \
    --model-name meta-llama/Llama-2-7b-hf \
    --output-dir ./exported_model

# Multi-node training (2 nodes × 4 GPUs, tp_size=4)
deepspeed --num_nodes=2 --hostfile=hostfile scripts/train.py \
    --config config/default.yaml --tp-size 4
```

### Environment Variables

| Variable | Description |
|----------|-------------|
| `LOCAL_RANK` | Set automatically by the DeepSpeed launcher |
| `CUDA_VISIBLE_DEVICES` | Restrict which GPUs are used |
| `NCCL_DEBUG` | Set to `INFO` for NCCL debugging output |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Adding a New Model Configuration

1. Create a new YAML file in `config/experiments/`
2. Set `model.name_or_path` to the HuggingFace model ID
3. Adjust `tensor_parallel.autotp_size` based on your GPU count
4. Run with: `deepspeed --num_gpus=N scripts/train.py --config config/experiments/your_config.yaml`

---

## References

- [DeepSpeed Repository](https://github.com/deepspeedai/DeepSpeed)
- [DeepSpeed AutoTP Training Blog](https://github.com/deepspeedai/DeepSpeed/blob/master/blogs/huggingface-tp/README.md)
- [DeepSpeed Documentation](https://www.deepspeed.ai)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)

---

## License

This project is provided under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
