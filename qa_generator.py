"""
测试问答对生成器 — 从文档自动生成评测所需的问答对

使用 LLM 阅读文档, 生成多样化的测试问题 + 参考答案,
用于后续 RAG 系统的自动化评测。
"""

import random


def generate_qa_pairs(
    chunks: list[str],
    client,
    model: str = "deepseek-chat",
    num_questions: int = 10,
    progress_callback=None,
) -> list[dict]:
    """
    基于文档 chunks, 调用 LLM 生成测试问答对。

    返回: [{question, ground_truth, source_chunks}, ...]
      - question:      测试问题
      - ground_truth:  参考答案 (基于全文档)
      - source_chunks: 包含答案的 chunk 索引列表
    """
    # 抽取代表性 chunks (均匀采样, 确保覆盖面)
    if len(chunks) <= num_questions:
        sampled = chunks
    else:
        step = len(chunks) / num_questions
        sampled = [chunks[int(i * step)] for i in range(num_questions)]

    # 合并采样 chunks 作为生成素材
    full_context = "\n\n---\n\n".join(
        f"[片段 {i+1}]\n{chunk[:500]}" for i, chunk in enumerate(sampled[:15])
    )

    prompt = f"""你是一个测试数据集构建专家。请基于以下文档内容, 生成 {num_questions} 个高质量的问答对, 用于评测 RAG 系统。

【文档内容】
{full_context}

要求:
1. 问题覆盖不同类型: 事实查询、概念解释、对比分析、推理判断
2. 问题难度分布: 简单 (30%) · 中等 (50%) · 困难 (20%)
3. 每个问题应该能从文档中找到明确答案
4. 问题使用中文, 参考答案简洁准确

请以 JSON 数组格式输出, 示例如下:
```json
[
  {{"question": "DPO 是什么的缩写?", "answer": "Direct Preference Optimization, 直接偏好优化", "difficulty": "简单"}},
  {{"question": "DPO 与传统 RLHF 的主要区别是什么?", "answer": "DPO 不需要训练奖励模型, 直接通过偏好对优化策略", "difficulty": "中等"}}
]
```

只输出 JSON 数组, 不要输出其他内容:"""

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个专业的测试数据构建专家。请严格输出 JSON 数组格式。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=4096,
            response_format={"type": "json_object"},
        )

        import json
        text = resp.choices[0].message.content.strip()

        # 尝试提取 JSON
        # response_format 情况下直接解析
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            # 兜底: 尝试提取 ```json ... ``` 块
            import re
            match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL)
            if match:
                data = json.loads(match.group(1))
            else:
                data = []

        # 兼容各种 JSON 包裹格式
        if isinstance(data, dict):
            for key in data:
                if isinstance(data[key], list):
                    data = data[key]
                    break
            else:
                data = []

        qa_pairs = []
        for item in data[:num_questions]:
            if isinstance(item, dict) and "question" in item and "answer" in item:
                qa_pairs.append({
                    "question": item["question"],
                    "ground_truth": item["answer"],
                    "difficulty": item.get("difficulty", "中等"),
                })

        return qa_pairs

    except Exception as e:
        print(f"[QA 生成失败] {e}")
        return []