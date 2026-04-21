#!/usr/bin/env python3
"""
Model Evaluation Script
Evaluate fine-tuned Qwen3.5-9B code review model
"""

import argparse
import json
import torch
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset

def calculate_perplexity(model, tokenizer, texts, device="cuda"):
    """Calculate perplexity"""
    import math
    total_loss = 0
    total_length = 0

    model.eval()
    with torch.no_grad():
        for text in tqdm(texts, desc="Calculating perplexity"):
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item() * inputs["input_ids"].size(1)
            total_length += inputs["input_ids"].size(1)

    avg_loss = total_loss / total_length
    perplexity = math.exp(avg_loss)
    return perplexity

def generate_review(model, tokenizer, code, language="python", device="cuda"):
    """Generate code review"""
    # Qwen3.5 Chat format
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
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            top_p=0.9,
            top_k=50,
            repetition_penalty=1.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract model response
    if "<|im_start|>assistant" in response:
        response = response.split("<|im_start|>assistant")[-1].strip()
    if "<|im_end|>" in response:
        response = response.split("<|im_end|>")[0].strip()

    return response

def calculate_bleu_rouge(predictions, references):
    """计算 BLEU 和 ROUGE 分数"""
    try:
        import evaluate
        bleu = evaluate.load("bleu")
        rouge = evaluate.load("rouge")

        # BLEU
        bleu_result = bleu.compute(
            predictions=predictions,
            references=[[ref] for ref in references]
        )

        # ROUGE
        rouge_result = rouge.compute(
            predictions=predictions,
            references=references
        )

        return {
            "bleu": bleu_result["bleu"],
            "rouge1": rouge_result["rouge1"],
            "rouge2": rouge_result["rouge2"],
            "rougeL": rouge_result["rougeL"],
        }
    except Exception as e:
        print(f"⚠️ 计算 BLEU/ROUGE 失败: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="评估微调后的代码审查模型")
    parser.add_argument("--model-path", type=str, required=True,
                        help="模型路径 (合并后的模型或 LoRA 适配器)")
    parser.add_argument("--base-model", type=str, default="google/gemma-2-9b",
                        help="基础模型 (仅在使用 LoRA 适配器时需要)")
    parser.add_argument("--test-data", type=str, default="./data/processed/valid.jsonl",
                        help="测试数据路径")
    parser.add_argument("--output-dir", type=str, default="./evaluation_results",
                        help="评估结果输出目录")
    parser.add_argument("--num-samples", type=int, default=50,
                        help="评估样本数量 (-1 表示全部)")
    parser.add_argument("--use-lora", action="store_true",
                        help="是否使用 LoRA 适配器")

    args = parser.parse_args()

    print("=" * 60)
    print("模型评估")
    print("=" * 60)

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ==================== 1. 加载模型 ====================
    print("\n📦 加载模型...")

    if args.use_lora:
        from unsloth import FastLanguageModel
        from peft import PeftModel

        # 加载基础模型
        base_model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.base_model,
            max_seq_length=2048,
            dtype=torch.float16,
            load_in_4bit=False,
        )

        # 加载 LoRA 适配器
        model = PeftModel.from_pretrained(base_model, args.model_path)
        print(f"✅ 加载 LoRA 适配器: {args.model_path}")
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        print(f"✅ 加载合并模型: {args.model_path}")

    model.eval()

    # ==================== 2. 加载测试数据 ====================
    print("\n📊 加载测试数据...")

    if not Path(args.test_data).exists():
        print(f"❌ 测试数据不存在: {args.test_data}")
        print("   请先运行 python data/prepare_data.py --mode sample")
        return

    test_dataset = load_dataset('json', data_files=args.test_data, split='train')

    if args.num_samples > 0:
        test_dataset = test_dataset.select(range(min(args.num_samples, len(test_dataset))))

    print(f"✅ 测试样本数: {len(test_dataset)}")

    # ==================== 3. 生成评估 ====================
    print("\n🔄 生成代码审查...")

    results = []
    predictions = []
    references = []

    for i, sample in enumerate(tqdm(test_dataset, desc="评估中")):
        # 从文本中提取代码和参考审查
        text = sample.get("text", "")

        # 简单解析 (实际应用中可能需要更复杂的解析)
        if "<start_of_turn>user" in text and "<start_of_turn>model" in text:
            parts = text.split("<start_of_turn>model")
            prompt_part = parts[0]
            reference = parts[1].split("<end_of_turn>")[0].strip() if len(parts) > 1 else ""

            # 从提示中提取代码
            code = ""
            if "```" in prompt_part:
                code_blocks = prompt_part.split("```")
                if len(code_blocks) >= 2:
                    code = code_blocks[1]
                    if code.split('\n')[0].strip() in ['python', 'javascript', 'java']:
                        code = '\n'.join(code.split('\n')[1:])
        else:
            continue

        # 生成审查
        generated = generate_review(model, tokenizer, code)

        predictions.append(generated)
        references.append(reference)

        results.append({
            "id": i,
            "code": code[:500],  # 截断以便保存
            "reference": reference[:500],
            "generated": generated[:500],
        })

    # ==================== 4. 计算指标 ====================
    print("\n📈 计算评估指标...")

    # BLEU/ROUGE
    metrics = calculate_bleu_rouge(predictions, references)
    if metrics:
        print(f"\n自动评估指标:")
        print(f"  BLEU: {metrics['bleu']:.4f}")
        print(f"  ROUGE-1: {metrics['rouge1']:.4f}")
        print(f"  ROUGE-2: {metrics['rouge2']:.4f}")
        print(f"  ROUGE-L: {metrics['rougeL']:.4f}")

    # ==================== 5. 保存结果 ====================
    print("\n💾 保存评估结果...")

    # 保存详细结果
    results_file = output_dir / "evaluation_details.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            "model_path": args.model_path,
            "num_samples": len(results),
            "metrics": metrics,
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"✅ 详细结果保存到: {results_file}")

    # 保存评估报告
    report_file = output_dir / "evaluation_report.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write("# 模型评估报告\n\n")
        f.write(f"## 配置\n")
        f.write(f"- 模型路径: {args.model_path}\n")
        f.write(f"- 测试样本数: {len(results)}\n\n")
        f.write(f"## 评估指标\n")
        if metrics:
            f.write(f"| 指标 | 分数 |\n")
            f.write(f"|------|------|\n")
            f.write(f"| BLEU | {metrics['bleu']:.4f} |\n")
            f.write(f"| ROUGE-1 | {metrics['rouge1']:.4f} |\n")
            f.write(f"| ROUGE-2 | {metrics['rouge2']:.4f} |\n")
            f.write(f"| ROUGE-L | {metrics['rougeL']:.4f} |\n")
    print(f"✅ 评估报告保存到: {report_file}")

    # ==================== 6. 打印示例 ====================
    print("\n📝 生成示例:")
    print("-" * 60)
    for i, result in enumerate(results[:3]):
        print(f"\n【示例 {i+1}】")
        print(f"代码: {result['code'][:200]}...")
        print(f"\n参考审查: {result['reference'][:200]}...")
        print(f"\n生成审查: {result['generated'][:200]}...")
        print("-" * 60)

    print("\n✅ 评估完成!")

if __name__ == "__main__":
    main()
