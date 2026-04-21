# AI Code Review Assistant

Fine-tuned **Qwen3.5-9B** model for intelligent code review, trained on NVIDIA RTX 5060 Ti (16GB).

## Features

- Based on Qwen3.5-9B (9.4B params), fine-tuned with LoRA (0.31% trainable params)
- Automatically detects bugs, security vulnerabilities, and performance issues
- Provides detailed improvement suggestions with corrected code examples
- Bilingual support: Chinese and English code review
- Dual deployment: Gradio Web Demo + Ollama local inference

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Base Model | Qwen3.5-9B (Apache 2.0) |
| Fine-tuning | Unsloth + PEFT (LoRA, rank=16) |
| Precision | 4-bit QLoRA training, 16-bit merged output |
| Inference | Transformers / Ollama / Gradio |
| Hardware | NVIDIA RTX 5060 Ti (16GB VRAM) |
| CUDA | 12.8 (PyTorch Nightly) |

## Training Results

| Metric | Value |
|--------|-------|
| Trainable params | 29M / 9.4B (0.31%) |
| VRAM usage | 7.5 GB |
| Initial loss | 8.34 |
| Final train loss | 0.16 |
| Final eval loss | 0.024 |
| Training time (10 steps) | ~2.5 min |

## Quick Start

### 1. Setup

```bash
conda create -n qwen-ft python=3.13 -y
conda activate qwen-ft

# PyTorch Nightly (CUDA 12.8 for RTX 50 series)
pip3 install --pre torch torchvision torchaudio \
    --index-url https://download.pytorch.org/whl/nightly/cu128

# Unsloth + dependencies
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install -r requirements.txt
```

### 2. Prepare Data

```bash
python data/prepare_data.py --mode sample --num-samples 500
```

### 3. Fine-tune

```bash
# Test run (10 steps)
python src/finetune.py --test-run

# Full training (3 epochs)
python src/finetune.py --num-epochs 3
```

### 4. Inference

```bash
# CLI inference
python src/inference.py --model-path outputs/merged_model_16bit

# With custom code
python src/inference.py --model-path outputs/merged_model_16bit \
    --code "def calc(a, b): return a / b"
```

### 5. Web Demo

```bash
python app/app.py --model-path outputs/merged_model_16bit
# Open http://localhost:7860
```

### 6. Ollama Deployment

```bash
# Convert to GGUF
python scripts/convert_to_gguf.py --quantization q4_k_m

# Create Ollama model
ollama create code-reviewer -f Modelfile

# Run
ollama run code-reviewer
```

## Project Structure

```
qwen-code-reviewer/
├── app/
│   └── app.py                  # Gradio Web Demo
├── data/
│   ├── raw/                    # Raw data directory
│   ├── processed/              # Processed training data
│   ├── prepare_data.py         # Data generation & formatting
│   └── convert_format.py       # Data format converter
├── scripts/
│   └── convert_to_gguf.py      # GGUF conversion for Ollama
├── src/
│   ├── finetune.py             # Main fine-tuning script
│   ├── inference.py            # CLI inference
│   └── evaluate.py             # Model evaluation
├── outputs/                    # Training output (gitignored)
├── .gitignore
├── check_environment.py        # Environment verification
├── requirements.txt
└── README.md
```

## Fine-tuning Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| LoRA rank | 16 | Low-rank adaptation dimension |
| LoRA alpha | 32 | Scaling factor (2x rank) |
| Learning rate | 2e-4 | Cosine schedule |
| Batch size | 1 x 8 GA | Effective batch size 8 |
| Max seq length | 2048 | Token limit |
| Optimizer | adamw_8bit | Memory-efficient Adam |
| Target modules | q/k/v/o_proj, gate/up/down_proj | Attention + MLP |

## Example Output

**Input:**
```python
def process_data(items):
    result = []
    for i in range(len(items)):
        if items[i] != None:
            result.append(items[i].strip())
    return result
```

**Output:**
> **Code Review:**
> 1. **Python Style** - `items[i] != None` should use `items[i] is not None`
> 2. **Potential AttributeError** - `items[i]` may not have `strip()` method
> 3. **Performance** - Use list comprehension for cleaner code
> 4. **Improved version:**
> ```python
> def process_data(items: list[str | None]) -> list[str]:
>     return [item.strip() for item in items if isinstance(item, str)]
> ```

## License

This project is for learning and research. Qwen3.5-9B is licensed under Apache 2.0.

## Acknowledgments

- [Qwen Team](https://github.com/QwenLM/Qwen) - Base model
- [Unsloth](https://github.com/unslothai/unsloth) - Efficient fine-tuning
- [Hugging Face](https://huggingface.co/) - Models & tools
