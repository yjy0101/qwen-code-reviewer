#!/usr/bin/env python3
"""
Gradio Web Demo - AI Code Review Assistant
Based on fine-tuned Qwen3.5-9B model
"""

import os
import argparse
import torch
import gradio as gr
from pathlib import Path

# Environment setup
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HOME"] = "G:/AI_agent/hf_cache"
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)
os.environ["NO_PROXY"] = "*"

# Global variables
MODEL = None
TOKENIZER = None


def load_model(model_path):
    """Load model"""
    global MODEL, TOKENIZER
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

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    MODEL = model
    TOKENIZER = tokenizer
    return model, tokenizer


def review_code(code, language, temperature, max_tokens):
    """Review code using the fine-tuned model"""
    if not code.strip():
        return "Please enter code to review."

    if MODEL is None:
        return "Model not loaded."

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

    inputs = TOKENIZER(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(MODEL.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = MODEL.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            do_sample=True,
            pad_token_id=TOKENIZER.eos_token_id,
        )

    response = TOKENIZER.decode(outputs[0], skip_special_tokens=True)

    # Extract assistant response
    if "<|im_start|>assistant" in response:
        response = response.split("<|im_start|>assistant")[-1].strip()
    if "<|im_end|>" in response:
        response = response.split("<|im_end|>")[0].strip()
    # Fallback: find "assistant" marker after special tokens removed
    if "assistant\n" in response:
        response = response.split("assistant\n")[-1].strip()

    return response


def create_demo():
    """Create Gradio Demo"""

    with gr.Blocks(
        title="AI Code Review Assistant",
    ) as demo:

        gr.Markdown(
            """
            # AI Code Review Assistant
            Based on Qwen3.5-9B fine-tuned model

            Automatically detect bugs, security vulnerabilities, and performance issues.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                language = gr.Dropdown(
                    choices=["python", "javascript", "java", "cpp", "go", "rust", "typescript"],
                    value="python",
                    label="Programming Language",
                )

                with gr.Accordion("Advanced Settings", open=False):
                    temperature = gr.Slider(
                        minimum=0.1, maximum=1.0, value=0.7, step=0.1,
                        label="Temperature",
                    )
                    max_tokens = gr.Slider(
                        minimum=128, maximum=1024, value=512, step=128,
                        label="Max Output Length",
                    )

            with gr.Column(scale=1):
                gr.Markdown(
                    """
                    ### How to use
                    1. Select programming language
                    2. Paste code on the left
                    3. Click "Start Review"
                    4. See results on the right
                    """
                )

        with gr.Row():
            with gr.Column(scale=1):
                code_input = gr.Code(
                    label="Input Code",
                    language="python",
                    lines=15,
                )
                submit_btn = gr.Button("Start Review", variant="primary", size="lg")

            with gr.Column(scale=1):
                review_output = gr.Markdown(
                    label="Review Result",
                )

        # Examples
        gr.Examples(
            examples=[
                ["python", 'def calc(a, b):\n    return a / b'],
                ["python", 'def read_file(filename):\n    f = open(filename, \'r\')\n    data = f.read()\n    f.close()\n    return data'],
                ["javascript", 'function fetchData(url) {\n    var response = httpGet(url);\n    return JSON.parse(response);\n}'],
                ["python", 'def check_password(password):\n    if password == "admin123":\n        return True\n    return False'],
            ],
            inputs=[language, code_input],
        )

        # Event binding
        submit_btn.click(
            fn=review_code,
            inputs=[code_input, language, temperature, max_tokens],
            outputs=review_output,
        )

        gr.Markdown(
            """
            ---
            **Tech Stack**: Qwen3.5-9B + Unsloth + LoRA | RTX 5060 Ti (16GB)
            """
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="AI Code Review Assistant Demo")
    parser.add_argument("--model-path", type=str, default="./outputs/merged_model_16bit",
                        help="Model path")
    parser.add_argument("--share", action="store_true",
                        help="Create public share link")
    parser.add_argument("--port", type=int, default=7860,
                        help="Server port")

    args = parser.parse_args()

    print("=" * 60)
    print("Starting AI Code Review Assistant")
    print("=" * 60)

    if not Path(args.model_path).exists():
        print(f"[ERROR] Model not found: {args.model_path}")
        print("Please run fine-tuning first.")
        return

    load_model(args.model_path)
    print("[OK] Model loaded")

    demo = create_demo()

    print(f"\n[START] Web server: http://localhost:{args.port}")
    if args.share:
        print("[SHARE] Public link will be generated")

    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
