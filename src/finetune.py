#!/usr/bin/env python3
"""
Qwen3.5-9B Code Review Assistant Fine-tuning Script
Using Unsloth + LoRA for efficient fine-tuning
Optimized for RTX 5060 Ti (16GB)
"""

import os

# ============ Environment Setup (MUST be before any imports) ============
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HOME"] = "G:/AI_agent/hf_cache"
os.environ["HF_HUB_CACHE"] = "G:/AI_agent/hf_cache"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"
os.environ["UNSLOTH_FIX_UNTRAINED_TOKENS"] = "0"
os.environ["ACCELERATE_BYPASS_DEVICE_MAP"] = "true"
os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

# This script targets single-GPU training; clear stale distributed env vars.
for _dist_key in [
    "LOCAL_RANK",
    "RANK",
    "WORLD_SIZE",
    "NODE_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
]:
    os.environ.pop(_dist_key, None)

# Import modules
import argparse
from datetime import datetime
from pathlib import Path

import torch

# Import unsloth before trl/transformers/peft to enable all optimizations
from unsloth import FastLanguageModel
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

# Monkey patch fix_untrained_tokens before it's called
def patch_unsloth():
    try:
        import unsloth_zoo.tokenizer_utils
        unsloth_zoo.tokenizer_utils.fix_untrained_tokens = lambda *args, **kwargs: None
        print("[INFO] Patched fix_untrained_tokens for Qwen3.5 compatibility")
    except Exception as e:
        print(f"[WARN] Could not patch unsloth: {e}")

patch_unsloth()


def _get_text_tokenizer(processing_class):
    """Return the underlying text tokenizer if a processor is provided."""
    return getattr(processing_class, "tokenizer", processing_class)


def _token_exists_in_vocab(tokenizer, token):
    if not token:
        return False
    try:
        token_id = tokenizer.convert_tokens_to_ids(token)
    except Exception:
        return False
    if token_id is None:
        return False

    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    unk_token = getattr(tokenizer, "unk_token", None)
    if unk_token_id is not None and token_id == unk_token_id and token != unk_token:
        return False
    return True


def _resolve_special_tokens(processing_class):
    """Resolve EOS/PAD tokens that are guaranteed to exist in vocab."""
    text_tokenizer = _get_text_tokenizer(processing_class)

    eos_candidates = [
        getattr(text_tokenizer, "eos_token", None),
        "<|im_end|>",
        "<|endoftext|>",
        "</s>",
    ]
    eos_token = next((t for t in eos_candidates if _token_exists_in_vocab(text_tokenizer, t)), None)
    if eos_token is None:
        raise ValueError(
            "Could not resolve a valid EOS token from tokenizer vocabulary. "
            "Please verify base model tokenizer special tokens."
        )
    text_tokenizer.eos_token = eos_token

    pad_candidates = [
        getattr(text_tokenizer, "pad_token", None),
        eos_token,
        "<|endoftext|>",
        "</s>",
    ]
    pad_token = next((t for t in pad_candidates if _token_exists_in_vocab(text_tokenizer, t)), eos_token)
    text_tokenizer.pad_token = pad_token

    if getattr(text_tokenizer, "pad_token_id", None) is None:
        text_tokenizer.pad_token = text_tokenizer.eos_token

    return text_tokenizer, text_tokenizer.eos_token, text_tokenizer.pad_token


def _normalize_accelerator_distributed_type(accelerator):
    """Fix unsloth edge case where distributed_type becomes a callable."""
    dist_attr = getattr(accelerator, "distributed_type", None)
    if callable(dist_attr):
        resolved = getattr(getattr(accelerator, "state", None), "distributed_type", None)
        if resolved is not None:
            accelerator.distributed_type = resolved
            print(f"[INFO] Normalized accelerate distributed_type to: {resolved}")


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5-9B Code Review Model Fine-tuning")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen3.5-9B",
                        help="Base model name")
    parser.add_argument("--train-data", type=str, default="./data/processed/train.jsonl",
                        help="Training data path")
    parser.add_argument("--valid-data", type=str, default="./data/processed/valid.jsonl",
                        help="Validation data path")
    parser.add_argument("--output-dir", type=str, default="./outputs",
                        help="Output directory")
    parser.add_argument("--max-seq-length", type=int, default=2048,
                        help="Max sequence length")
    parser.add_argument("--lora-r", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32,
                        help="LoRA alpha")
    parser.add_argument("--learning-rate", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Per-device batch size")
    parser.add_argument("--gradient-accumulation", type=int, default=8,
                        help="Gradient accumulation steps")
    parser.add_argument("--max-steps", type=int, default=500,
                        help="Max training steps (-1 for full epoch)")
    parser.add_argument("--num-epochs", type=int, default=3,
                        help="Number of epochs")
    parser.add_argument("--warmup-ratio", type=float, default=0.05,
                        help="Warmup ratio")
    parser.add_argument("--logging-steps", type=int, default=10,
                        help="Logging interval")
    parser.add_argument("--save-steps", type=int, default=100,
                        help="Save interval")
    parser.add_argument("--use-wandb", action="store_true",
                        help="Use Weights & Biases")
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable 4-bit quantization (recommended for 16GB VRAM). Use --no-load-in-4bit to disable.",
    )
    parser.add_argument("--test-run", action="store_true",
                        help="Test run (only train a few steps)")

    args = parser.parse_args()

    # Test run configuration
    if args.test_run:
        args.max_steps = 10
        args.logging_steps = 1
        args.save_steps = 5
        print("[TEST] Test run mode: max_steps=10")

    print("=" * 60)
    print("Qwen3.5-9B Code Review Model Fine-tuning")
    print("=" * 60)
    print(f"Base model: {args.model_name}")
    print(f"Training data: {args.train_data}")
    print(f"Output directory: {args.output_dir}")
    print(f"LoRA rank: {args.lora_r}, alpha: {args.lora_alpha}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Batch size: {args.batch_size} x {args.gradient_accumulation} = {args.batch_size * args.gradient_accumulation}")
    print("=" * 60)

    # ==================== 1. Load Model ====================
    print("\n[LOAD] Loading model...")

    dtype = None  # Auto-detect
    device_map = "auto"
    if args.load_in_4bit:
        device_map = {"": 0}
        print("Using 4-bit quantization (single GPU, auto dtype)")
    else:
        print("[WARN] 16-bit mode may offload parameters to CPU/meta on 16GB cards")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=dtype,
        load_in_4bit=args.load_in_4bit,
        device_map=device_map,
    )

    print(f"[OK] Model loaded")
    print(f"   VRAM usage: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    # Resolve tokenizer tokens explicitly to avoid SFTTrainer EOS validation errors.
    text_tokenizer, eos_token, pad_token = _resolve_special_tokens(tokenizer)
    print(f"   EOS token: {eos_token}")
    print(f"   PAD token: {pad_token}")

    # ==================== 2. Configure LoRA ====================
    print("\n[CONFIG] Configuring LoRA...")

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=0,  # Use 0 for better performance
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=True,
        loftq_config=None,
    )

    print(f"[OK] LoRA configured")
    print("   Trainable parameters:")
    model.print_trainable_parameters()

    # ==================== 3. Load Data ====================
    print("\n[DATA] Loading training data...")

    # Check if data files exist
    if not Path(args.train_data).exists():
        print(f"[ERROR] Training data not found: {args.train_data}")
        print("   Please run: python data/prepare_data.py --mode sample")
        return

    train_dataset = load_dataset('json', data_files=args.train_data, split='train')
    print(f"[OK] Training set: {len(train_dataset)} samples")

    valid_dataset = None
    if Path(args.valid_data).exists():
        valid_dataset = load_dataset('json', data_files=args.valid_data, split='train')
        print(f"[OK] Validation set: {len(valid_dataset)} samples")

    # ==================== 4. Training Arguments ====================
    print("\n[SETUP] Configuring training arguments...")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = f"qwen-codereview-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    # Use SFTConfig for trl >= 0.24.0
    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        warmup_ratio=args.warmup_ratio,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        learning_rate=args.learning_rate,
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        report_to="wandb" if args.use_wandb else "none",
        run_name=run_name if args.use_wandb else None,
        eval_strategy="steps" if valid_dataset else "no",
        eval_steps=args.save_steps if valid_dataset else None,
        save_strategy="steps",
        load_best_model_at_end=True if valid_dataset else False,
        metric_for_best_model="eval_loss" if valid_dataset else None,
        # SFT-specific settings
        max_length=args.max_seq_length,
        dataset_text_field="text",
        packing=False,
        eos_token=eos_token,
        pad_token=pad_token,
    )

    # ==================== 5. Create Trainer ====================
    print("\n[START] Starting training...")

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        processing_class=text_tokenizer,
    )

    _normalize_accelerator_distributed_type(trainer.accelerator)

    # Show GPU status
    print(f"\nGPU Status:")
    print(f"  VRAM used: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    print(f"  VRAM cached: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")
    print(
        "  Accelerate:",
        f"distributed_type={trainer.accelerator.distributed_type}",
        f"num_processes={trainer.accelerator.num_processes}",
        f"parallel_mode={trainer.args.parallel_mode}",
        f"local_rank={trainer.args.local_rank}",
    )

    # ==================== 6. Start Training ====================
    trainer.train()

    print("\n[OK] Training completed!")

    # ==================== 7. Save Model ====================
    print("\n[SAVE] Saving model...")

    # Save LoRA adapter
    lora_path = output_dir / "lora_adapter"
    model.save_pretrained(str(lora_path))
    tokenizer.save_pretrained(str(lora_path))
    print(f"[OK] LoRA adapter saved to: {lora_path}")

    # Merge and save full model (16-bit)
    merged_path = output_dir / "merged_model_16bit"
    model.save_pretrained_merged(
        str(merged_path),
        tokenizer,
        save_method="merged_16bit",
    )
    print(f"[OK] Merged model saved to: {merged_path}")

    # Save training config
    config_path = output_dir / "training_config.txt"
    with open(config_path, 'w') as f:
        f.write(f"Training completed at: {datetime.now()}\n")
        f.write(f"Base model: {args.model_name}\n")
        f.write(f"LoRA rank: {args.lora_r}\n")
        f.write(f"LoRA alpha: {args.lora_alpha}\n")
        f.write(f"Learning rate: {args.learning_rate}\n")
        f.write(f"Max steps: {args.max_steps}\n")
        try:
            f.write(f"Final loss: {trainer.state.log_history[-1].get('train_loss', 'N/A')}\n")
        except:
            f.write(f"Final loss: N/A\n")
    print(f"[OK] Training config saved to: {config_path}")

    print("\n" + "=" * 60)
    print("[DONE] Fine-tuning completed!")
    print("=" * 60)
    print(f"Next steps:")
    print(f"  1. Evaluate: python src/evaluate.py --model-path {merged_path}")
    print(f"  2. Test inference: python src/inference.py --model-path {merged_path}")
    print(f"  3. Launch demo: python app/app.py --model-path {merged_path}")


if __name__ == "__main__":
    main()
