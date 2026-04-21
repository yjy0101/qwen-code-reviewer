#!/usr/bin/env python3
"""
Convert fine-tuned model to GGUF format for Ollama deployment
"""

import os
import sys
import argparse
from pathlib import Path

os.environ["HF_HOME"] = "G:/AI_agent/hf_cache"
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)


def convert_to_gguf(model_path, output_path, quantization="q4_k_m"):
    """Convert model to GGUF format using llama.cpp"""
    print("=" * 60)
    print("Converting model to GGUF format")
    print("=" * 60)

    # Check if llama.cpp is available
    llama_cpp = Path("G:/AI_agent/llama.cpp")
    if not llama_cpp.exists():
        print("[INFO] Cloning llama.cpp...")
        os.system("cd G:/AI_agent && git clone https://github.com/ggerganov/llama.cpp")

    # Check if convert script exists
    convert_script = llama_cpp / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        print("[ERROR] convert_hf_to_gguf.py not found in llama.cpp")
        print("Please update llama.cpp: cd G:/AI_agent/llama.cpp && git pull")
        return False

    # Set output path
    if output_path is None:
        output_path = f"G:/AI_agent/qwen-code-reviewer/qwen-codereview-{quantization}.gguf"

    # Convert to GGUF (F16 first, then quantize)
    f16_path = output_path.replace(f"-{quantization}", "-f16")

    # Use absolute paths
    abs_model_path = Path(model_path).resolve()
    abs_f16_path = Path(f16_path).resolve()

    print(f"\n[STEP 1] Converting to F16 GGUF...")
    cmd = f'cd G:/AI_agent/llama.cpp && python convert_hf_to_gguf.py "{abs_model_path}" --outfile "{abs_f16_path}" --outtype f16'
    print(f"Running: {cmd}")
    ret = os.system(cmd)
    if ret != 0:
        print("[ERROR] F16 conversion failed")
        return False

    print(f"\n[STEP 2] Quantizing to {quantization}...")
    # Find llama-quantize binary
    quantize_bin = llama_cpp / "llama-quantize"
    if sys.platform == "win32":
        quantize_bin = str(quantize_bin) + ".exe"

    if Path(quantize_bin).exists():
        cmd = f'"{quantize_bin}" "{f16_path}" "{output_path}" {quantization}'
        print(f"Running: {cmd}")
        ret = os.system(cmd)
        if ret != 0:
            print("[WARN] Quantization failed, keeping F16 version")
            output_path = f16_path
        else:
            # Remove intermediate F16 file
            try:
                os.remove(f16_path)
            except:
                pass
    else:
        print("[WARN] llama-quantize not found, keeping F16 version")
        print("  Build llama.cpp first: cd G:/AI_agent/llama.cpp && make")
        output_path = f16_path

    print(f"\n[OK] GGUF model saved to: {output_path}")
    return output_path


def create_ollama_model(gguf_path, model_name="code-reviewer"):
    """Create Ollama Modelfile"""
    modelfile_path = Path(gguf_path).parent / "Modelfile"
    gguf_filename = Path(gguf_path).name

    modelfile_content = f"""FROM ./{gguf_filename}

PARAMETER temperature 0.7
PARAMETER top_p 0.9
PARAMETER top_k 50
PARAMETER repeat_penalty 1.1

SYSTEM \"\"\"You are a professional code review assistant. When given code, analyze it for:
1. Code quality and readability
2. Potential bugs or errors
3. Performance issues
4. Security vulnerabilities
5. Best practices

Provide clear, actionable feedback with code examples when suggesting improvements.
Respond in the same language as the code comments or in Chinese for Chinese code.\"\"\"
"""

    with open(modelfile_path, 'w', encoding='utf-8') as f:
        f.write(modelfile_content)

    print(f"\n[OK] Modelfile created: {modelfile_path}")
    print(f"\nTo deploy with Ollama:")
    print(f"  1. cd {Path(gguf_path).parent}")
    print(f"  2. ollama create {model_name} -f Modelfile")
    print(f"  3. ollama run {model_name}")

    return modelfile_path


def main():
    parser = argparse.ArgumentParser(description="Convert model to GGUF for Ollama")
    parser.add_argument("--model-path", type=str, default="./outputs/merged_model_16bit",
                        help="Path to merged model")
    parser.add_argument("--output", type=str, default=None,
                        help="Output GGUF path")
    parser.add_argument("--quantization", type=str, default="q4_k_m",
                        choices=["q4_k_m", "q5_k_m", "q8_0", "f16"],
                        help="Quantization method")
    parser.add_argument("--ollama-name", type=str, default="code-reviewer",
                        help="Ollama model name")

    args = parser.parse_args()

    if not Path(args.model_path).exists():
        print(f"[ERROR] Model not found: {args.model_path}")
        return

    gguf_path = convert_to_gguf(args.model_path, args.output, args.quantization)
    if gguf_path:
        create_ollama_model(gguf_path, args.ollama_name)


if __name__ == "__main__":
    main()
