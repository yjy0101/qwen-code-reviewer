#!/usr/bin/env python3
"""
Inference Script - Use fine-tuned Qwen3.5-9B code review model
Supports direct code review, batch processing, and interactive modes
"""

import os
import argparse
import torch
from pathlib import Path

# Environment setup
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HOME"] = "G:/AI_agent/hf_cache"
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)
os.environ["NO_PROXY"] = "*"


def load_model(model_path, use_lora=False, base_model=None):
    """Load model"""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading model: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
    )

    # Fix pad token if needed
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return model, tokenizer


def review_code(model, tokenizer, code, language="python", max_new_tokens=512):
    """Generate code review"""
    prompt = f"""<|im_start|>user
Please review the following {language} code and point out potential issues:

```{language}
{code}
```

Please review from these aspects:
1. Code quality and readability
2. Potential bugs or errors
3. Performance issues
4. Security vulnerabilities
5. Best practices<|im_end|>
<|im_start|>assistant
"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract assistant response
    if "<|im_start|>assistant" in response:
        response = response.split("<|im_start|>assistant")[-1].strip()
    if "<|im_end|>" in response:
        response = response.split("<|im_end|>")[0].strip()

    return response


def main():
    parser = argparse.ArgumentParser(description="Code Review Inference")
    parser.add_argument("--model-path", type=str, default="./outputs/merged_model_16bit",
                        help="Model path")
    parser.add_argument("--code", type=str,
                        help="Code to review (direct mode)")
    parser.add_argument("--language", type=str, default="python",
                        help="Programming language")
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="Max generation tokens")

    args = parser.parse_args()

    # Load model
    model, tokenizer = load_model(args.model_path)
    print(f"[OK] Model loaded. EOS: {tokenizer.eos_token}")

    # Direct review mode
    test_code = args.code or """def process_data(items):
    result = []
    for i in range(len(items)):
        if items[i] != None:
            result.append(items[i].strip())
    return result"""

    print("\n" + "=" * 60)
    print("Input Code:")
    print("=" * 60)
    print(test_code)

    print("\n" + "=" * 60)
    print("Review Result:")
    print("=" * 60)
    review = review_code(model, tokenizer, test_code, args.language, args.max_tokens)
    print(review)
    print("=" * 60)


if __name__ == "__main__":
    main()
