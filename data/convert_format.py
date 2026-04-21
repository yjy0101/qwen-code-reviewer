#!/usr/bin/env python3
"""Convert raw data to training format (add text field) for Qwen3.5-9B"""

import json
from pathlib import Path

def convert_to_training_format(input_file, output_file):
    """Convert to training format"""
    samples = []

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)

            # Build Qwen3.5 chat format text
            text = f"""<|im_start|>user
Please review the following {item['language']} code and point out potential issues:

```{item['language']}
{item['code']}
```

Please review from these aspects:
1. Code quality and readability
2. Potential bugs or errors
3. Performance issues
4. Security vulnerabilities
5. Best practices<|im_end|>
<|im_start|>assistant
{item['review']}<|im_end|>"""

            samples.append({
                "id": item["id"],
                "text": text,
                "code": item["code"],
                "review": item["review"],
                "language": item["language"]
            })

    # 划分训练集和验证集 (90/10)
    import random
    random.seed(42)
    random.shuffle(samples)

    split_idx = int(len(samples) * 0.9)
    train_data = samples[:split_idx]
    valid_data = samples[split_idx:]

    # 保存训练集
    output_path = Path(output_file).parent
    train_file = output_path / "train.jsonl"
    with open(train_file, 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    # 保存验证集
    valid_file = output_path / "valid.jsonl"
    with open(valid_file, 'w', encoding='utf-8') as f:
        for item in valid_data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    return len(train_data), len(valid_data)

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    processed_dir = project_root / "data" / "processed"

    input_file = processed_dir / "code_review_samples.jsonl"
    output_file = processed_dir / "train.jsonl"

    train_count, valid_count = convert_to_training_format(input_file, output_file)
    print(f"Train: {train_count}, Valid: {valid_count}")
