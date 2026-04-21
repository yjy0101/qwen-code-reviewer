#!/usr/bin/env python3
"""
Data Preparation Script - Prepare data for Qwen3.5-9B code review fine-tuning
Supports multiple dataset format conversions
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any
from datasets import load_dataset, Dataset
import random

# Qwen3.5 Chat Template
QWEN_CHAT_TEMPLATE = """<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
{response}<|im_end|>
"""

def format_code_review_prompt(code: str, language: str = "python") -> str:
    """格式化代码审查提示"""
    return f"""请审查以下{language}代码，指出潜在问题并给出改进建议：

```{language}
{code}
```

请从以下几个方面进行审查：
1. 代码质量和可读性
2. 潜在的 bug 或错误
3. 性能问题
4. 安全隐患
5. 最佳实践建议"""

def create_sample_dataset(output_path: str, num_samples: int = 100):
    """创建示例数据集（用于测试）"""
    samples = []

    # 示例代码审查数据
    code_examples = [
        {
            "code": '''def calc(a, b):
    return a / b''',
            "review": """**代码审查结果：**

1. **除零风险** ❌
   - 问题：未处理 `b=0` 的情况，可能导致 `ZeroDivisionError`
   - 修复：添加除零检查

2. **类型安全** ⚠️
   - 问题：未验证输入参数类型
   - 建议：添加类型注解和类型检查

3. **改进建议：**
```python
def calc(a: float, b: float) -> float:
    \"\"\"安全除法计算\"\"\"
    if b == 0:
        raise ValueError("除数不能为零")
    return a / b
```""",
            "language": "python"
        },
        {
            "code": '''def process_data(items):
    result = []
    for i in range(len(items)):
        if items[i] != None:
            result.append(items[i].strip())
    return result''',
            "review": """**代码审查结果：**

1. **Python 风格问题** ⚠️
   - `items[i] != None` 应使用 `items[i] is not None`
   - 建议使用列表推导式简化代码

2. **潜在 AttributeError** ❌
   - 问题：`items[i]` 可能没有 `strip()` 方法
   - 修复：添加类型检查或 try-except

3. **性能优化** 💡
   - 当前实现需要遍历两次（检查 + strip）

4. **改进建议：**
```python
def process_data(items: list[str | None]) -> list[str]:
    \"\"\"处理数据列表，过滤 None 并去除空白\"\"\"
    return [item.strip() for item in items if isinstance(item, str)]
```""",
            "language": "python"
        },
        {
            "code": '''class UserManager:
    users = []

    def add_user(self, name):
        self.users.append(name)

    def get_user(self, index):
        return self.users[index]''',
            "review": """**代码审查结果：**

1. **类变量误用** ❌ 严重
   - `users = []` 是类变量，所有实例共享
   - 应该是实例变量 `self.users = []`

2. **索引越界风险** ⚠️
   - `get_user` 未处理无效索引

3. **缺少类型注解** 💡
   - 建议添加类型提示

4. **改进建议：**
```python
from typing import Optional

class UserManager:
    def __init__(self) -> None:
        self.users: list[str] = []

    def add_user(self, name: str) -> None:
        \"\"\"添加用户\"\"\"
        self.users.append(name)

    def get_user(self, index: int) -> Optional[str]:
        \"\"\"获取用户，索引无效返回 None\"\"\"
        if 0 <= index < len(self.users):
            return self.users[index]
        return None
```""",
            "language": "python"
        },
        {
            "code": '''async def fetch_data(url):
    response = requests.get(url)
    return response.json()''',
            "review": """**代码审查结果：**

1. **异步函数中使用同步请求** ❌ 严重
   - `requests.get()` 是同步调用，会阻塞事件循环
   - 应使用 `aiohttp` 或 `httpx`

2. **缺少错误处理** ⚠️
   - 网络请求可能失败
   - JSON 解析可能出错

3. **改进建议：**
```python
import aiohttp
from typing import Any

async def fetch_data(url: str) -> dict[str, Any]:
    \"\"\"异步获取 JSON 数据\"\"\"
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as response:
            response.raise_for_status()
            return await response.json()
```""",
            "language": "python"
        },
        {
            "code": '''def check_password(password):
    if password == "admin123":
        return True
    return False''',
            "review": """**代码审查结果：**

1. **硬编码密码** ❌ 严重安全风险
   - 密码明文硬编码在源代码中
   - 应使用环境变量或配置文件

2. **弱密码** ❌
   - "admin123" 是常见弱密码

3. **明文比较** ⚠️
   - 应使用 `secrets.compare_digest()` 防止时序攻击

4. **改进建议：**
```python
import os
import secrets
from hashlib import sha256

def check_password(password: str) -> bool:
    \"\"\"安全地验证密码\"\"\"
    expected = os.environ.get("ADMIN_PASSWORD_HASH", "")
    password_hash = sha256(password.encode()).hexdigest()
    return secrets.compare_digest(password_hash, expected)
```""",
            "language": "python"
        },
        {
            "code": '''def read_file(filename):
    f = open(filename, 'r')
    data = f.read()
    f.close()
    return data''',
            "review": """**代码审查结果：**

1. **资源未安全释放** ⚠️
   - 如果 `read()` 抛出异常，文件不会关闭
   - 应使用 `with` 语句

2. **编码问题** 💡
   - 未指定编码，可能导致跨平台问题

3. **改进建议：**
```python
from pathlib import Path

def read_file(filename: str | Path, encoding: str = "utf-8") -> str:
    \"\"\"安全读取文件内容\"\"\"
    with open(filename, 'r', encoding=encoding) as f:
        return f.read()

# 或使用 Path
def read_file_v2(filename: str | Path) -> str:
    return Path(filename).read_text(encoding="utf-8")
```""",
            "language": "python"
        },
        {
            "code": '''import sqlite3

def get_user(user_id):
    conn = sqlite3.connect('db.sqlite')
    cursor = conn.cursor()
    cursor.execute(f"SELECT * FROM users WHERE id = {user_id}")
    return cursor.fetchone()''',
            "review": """**代码审查结果：**

1. **SQL 注入漏洞** ❌ 严重安全风险
   - 使用 f-string 构建 SQL 查询
   - 应使用参数化查询

2. **数据库连接未关闭** ⚠️
   - 连接泄漏问题

3. **改进建议：**
```python
import sqlite3
from contextlib import contextmanager
from typing import Optional, Any

@contextmanager
def get_db_connection():
    \"\"\"数据库连接上下文管理器\"\"\"
    conn = sqlite3.connect('db.sqlite')
    try:
        yield conn
    finally:
        conn.close()

def get_user(user_id: int) -> Optional[tuple[Any, ...]]:
    \"\"\"安全获取用户信息\"\"\"
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        return cursor.fetchone()
```""",
            "language": "python"
        },
        {
            "code": '''def factorial(n):
    if n == 0:
        return 1
    return n * factorial(n - 1)''',
            "review": """**代码审查结果：**

1. **缺少输入验证** ⚠️
   - 负数会导致无限递归
   - 非整数可能导致意外行为

2. **栈溢出风险** ⚠️
   - 对于大数会触发 `RecursionError`

3. **改进建议：**
```python
import math
from typing import Union

def factorial(n: Union[int, float]) -> int:
    \"\"\"计算阶乘，支持非负整数\"\"\"
    # 使用 math.factorial 更高效
    if isinstance(n, float) and not n.is_integer():
        raise ValueError("阶乘只支持整数")

    n = int(n)
    if n < 0:
        raise ValueError("阶乘不支持负数")

    return math.factorial(n)

# 或者迭代实现避免栈溢出
def factorial_iterative(n: int) -> int:
    if n < 0:
        raise ValueError("阶乘不支持负数")
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result
```""",
            "language": "python"
        },
    ]

    # 生成指定数量的样本（重复并添加变体）
    for i in range(num_samples):
        example = code_examples[i % len(code_examples)]

        # 添加一些变体
        sample = {
            "id": f"sample_{i:04d}",
            "code": example["code"],
            "review": example["review"],
            "language": example["language"],
            "conversations": [
                {"from": "human", "value": format_code_review_prompt(example["code"], example["language"])},
                {"from": "model", "value": example["review"]}
            ]
        }
        samples.append(sample)

    # 打乱顺序
    random.seed(42)
    random.shuffle(samples)

    # 保存
    output_file = Path(output_path) / "code_review_samples.jsonl"
    with open(output_file, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f"✅ 生成 {len(samples)} 个样本到 {output_file}")
    return output_file

def convert_to_gemma_format(input_path: str, output_path: str):
    """将 JSONL 数据转换为 Gemma 训练格式"""
    data = []

    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            if "conversations" in item:
                # 转换对话格式
                conv = item["conversations"]
                text = ""
                for turn in conv:
                    if turn["from"] == "human":
                        text += f"<start_of_turn>user\n{turn['value']}<end_of_turn>\n"
                    else:
                        text += f"<start_of_turn>model\n{turn['value']}<end_of_turn>\n"
                data.append({"text": text, "id": item.get("id", "")})

    # 保存
    output_file = Path(output_path) / "train_data.jsonl"
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"✅ 转换 {len(data)} 条数据到 {output_file}")
    return output_file

def load_and_split_dataset(input_path: str, output_dir: str, test_size: float = 0.1):
    """加载数据并划分训练/验证集"""
    # 加载数据
    dataset = load_dataset('json', data_files=input_path, split='train')

    # 划分
    split = dataset.train_test_split(test_size=test_size, seed=42)

    # 保存
    output_dir = Path(output_dir)
    split['train'].to_json(output_dir / "train.jsonl")
    split['test'].to_json(output_dir / "valid.jsonl")

    print(f"✅ 训练集: {len(split['train'])} 条 -> {output_dir / 'train.jsonl'}")
    print(f"✅ 验证集: {len(split['test'])} 条 -> {output_dir / 'valid.jsonl'}")

    return split

def main():
    parser = argparse.ArgumentParser(description="准备代码审查微调数据")
    parser.add_argument("--mode", choices=["sample", "convert", "split"], default="sample",
                        help="运行模式: sample=生成示例数据, convert=转换格式, split=划分数据集")
    parser.add_argument("--input", type=str, help="输入文件路径")
    parser.add_argument("--output", type=str, default="./data/processed", help="输出目录")
    parser.add_argument("--num-samples", type=int, default=500, help="生成的样本数量")
    parser.add_argument("--test-size", type=float, default=0.1, help="验证集比例")

    args = parser.parse_args()

    # 确保输出目录存在
    Path(args.output).mkdir(parents=True, exist_ok=True)

    if args.mode == "sample":
        # 生成示例数据
        sample_file = create_sample_dataset(args.output, args.num_samples)
        # 转换格式
        train_file = convert_to_gemma_format(str(sample_file), args.output)
        # 划分数据集
        load_and_split_dataset(train_file, args.output, args.test_size)

    elif args.mode == "convert":
        if not args.input:
            print("❌ 请指定输入文件: --input <path>")
            return
        convert_to_gemma_format(args.input, args.output)

    elif args.mode == "split":
        if not args.input:
            print("❌ 请指定输入文件: --input <path>")
            return
        load_and_split_dataset(args.input, args.output, args.test_size)

    print("\n✅ 数据准备完成！")

if __name__ == "__main__":
    main()
