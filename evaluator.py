"""
RAG 评测引擎 — 基于 LLM-as-Judge 的自动化质量评估

五项核心指标:
  1. Faithfulness      — 答案是否忠实于上下文 (无幻觉)
  2. Context Relevancy — 检索到的上下文是否与问题相关
  3. Answer Relevancy  — 答案是否切题 (答即所问)
  4. Context Precision — 相关 chunk 是否排在高位 (加权)
  5. Context Recall    — 是否所有必要信息都被检索到

所有指标均使用 DeepSeek LLM 作为评判器, 输出 0~1 分数。
"""

import json


def _score_with_llm(prompt: str, client, model: str = "deepseek-chat") -> float:
    """通用 LLM 评分器: 发送 prompt, 期望返回 0~1 的浮点数"""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个严格且公正的评测专家。请只输出一个 0.0 到 1.0 之间的数字, 不要输出其他任何内容。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=16,
        )
        text = resp.choices[0].message.content.strip()
        # 尝试提取浮点数
        import re
        match = re.search(r"(\d+\.?\d*)", text)
        if match:
            return max(0.0, min(1.0, float(match.group(1))))
        return 0.0
    except Exception:
        return 0.0


# ═══════════════════════════════════════════════════
# 1. Faithfulness — 忠实度
# ═══════════════════════════════════════════════════

def evaluate_faithfulness(
    question: str,
    answer: str,
    contexts: list[str],
    client,
    model: str = "deepseek-chat",
) -> float:
    """
    评估生成答案是否忠实于检索到的上下文。
    策略：让 LLM 逐句将答案分解为断言，判断每个断言是否被上下文支撑。
    上下文--AI答案
    """
    context_text = "\n\n".join(contexts)

    prompt = f"""请评估以下 AI 回答是否忠实于给定的上下文。

【上下文】
{context_text}

【用户问题】
{question}

【AI 回答】
{answer}

请完成以下步骤：
1. 将 AI 回答拆解为独立的断言/声明 (claims)
2. 逐条检查每个断言是否能在上下文中找到依据
3. 计算: 有依据的断言数 / 总断言数

最终输出一个 0.0 到 1.0 之间的忠实度分数:
- 1.0: 所有断言都能在上下文中找到依据
- 0.0: 所有断言都是凭空编造的
- 0.5: 约一半断言有依据

请只输出数字："""

    return _score_with_llm(prompt, client, model)


# ═══════════════════════════════════════════════════
# 2. Context Relevancy — 上下文相关性
# ═══════════════════════════════════════════════════

def evaluate_context_relevancy(
    question: str,
    contexts: list[str],
    client,
    model: str = "deepseek-chat",
) -> float:
    """
    评估检索到的上下文与问题的相关程度。
    相关度高 = 检索精准; 相关度低 = 检索到了无关内容。
    上下文---问题：衡量检索有没有混入大量无关垃圾
    """
    context_text = "\n\n---\n\n".join(
        f"[片段 {i+1}]\n{c}" for i, c in enumerate(contexts)
    )

    prompt = f"""请评估以下检索到的文档片段与用户问题的相关性。

【用户问题】
{question}

【检索到的文档片段】
{context_text}

请逐条判断每个片段是否与问题相关，然后计算:
- 相关片段数 / 总片段数

输出一个 0.0 到 1.0 之间的相关性分数:
- 1.0: 所有片段都与问题直接相关
- 0.0: 所有片段都与问题无关
- 0.5: 约一半片段与问题有关

请只输出数字："""

    return _score_with_llm(prompt, client, model)


# ═══════════════════════════════════════════════════
# 3. Answer Relevancy — 答案相关性
# ═══════════════════════════════════════════════════

def evaluate_answer_relevancy(
    question: str,
    answer: str,
    client,
    model: str = "deepseek-chat",
) -> float:
    """
    评估答案是否切题 — 是否直接回答了用户的问题。
    问题--AI答案
    """
    prompt = f"""请评估以下 AI 回答是否切题、是否直接回答了用户的问题。

【用户问题】
{question}

【AI 回答】
{answer}

评估标准:
- 答案是否直接解决了问题中的核心诉求？
- 答案是否存在答非所问、转移话题、过于笼统等问题？

输出一个 0.0 到 1.0 之间的切题分数:
- 1.0: 完全切题, 直接精准地回答了问题
- 0.0: 完全跑题, 回答与问题无关
- 0.5: 部分相关但不够精准

请只输出数字："""

    return _score_with_llm(prompt, client, model)


# ═══════════════════════════════════════════════════
# 4. Context Precision — 上下文精度 (加权)
# ═══════════════════════════════════════════════════

def evaluate_context_precision(
    question: str,
    contexts: list[str],
    client,
    model: str = "deepseek-chat",
) -> float:
    """
    评估相关 chunk 是否排在检索结果的高位。
    加权机制: 排在靠前位置的相关 chunk 给更高权重。
    衡量排序模型（FAISS / 向量打分）是否把有用内容放前面
    """

    if not contexts:
        return 0.0

    context_text = "\n\n---\n\n".join(
        f"[排名 {i+1}]\n{c}" for i, c in enumerate(contexts)
    )

    prompt = f"""请评估以下检索结果中，相关文档片段的排序质量。

【用户问题】
{question}

【检索结果 (按排名排列)】
{context_text}

请判断每个片段是否与问题相关，然后计算加权精度:
- 排名第 1 的片段如果相关，权重为 1.0
- 排名第 2 的片段如果相关，权重为 0.8
- 排名第 3 的片段如果相关，权重为 0.6
- (以此类推)

最终分数 = sum(相关片段的权重) / sum(所有排名权重)

输出一个 0.0 到 1.0 之间的精度分数:
- 1.0: 相关片段全部排在最高位
- 0.0: 所有相关片段都排在末尾

请只输出数字："""

    return _score_with_llm(prompt, client, model)


# ═══════════════════════════════════════════════════
# 5. Context Recall — 上下文召回率
# ═══════════════════════════════════════════════════

def evaluate_context_recall(
    question: str,
    contexts: list[str],
    client,
    model: str = "deepseek-chat",
    ground_truth: str = "",
) -> float:
    """
    评估检索是否覆盖了回答所需的全部信息。

    使用 ground_truth（基于完整文档的参考答案）作为参照物而非 RAG 生成的 answer，
    避免循环论证：answer 本身受限于检索结果，用它评估召回率会系统性地低估信息遗漏。
    """
    context_text = "\n\n".join(contexts)

    prompt = f"""请评估检索到的上下文是否全面覆盖了参考答案中的关键信息。

【用户问题】
{question}

【参考答案 (基于完整文档，不受检索限制)】
{ground_truth}

【检索到的上下文】
{context_text}

请完成以下步骤：
1. 从参考答案中提取所有关键信息点
2. 逐条检查每个信息点是否能在检索到的上下文中找到
3. 计算: 上下文覆盖的信息点数 / 参考答案的总信息点数

输出一个 0.0 到 1.0 之间的召回分数:
- 1.0: 上下文完整覆盖了参考答案的全部信息点
- 0.0: 上下文遗漏了参考答案的所有关键信息
- 0.5: 上下文覆盖了约一半所需信息

请只输出数字："""

    return _score_with_llm(prompt, client, model)


# ═══════════════════════════════════════════════════
# 综合评测
# ═══════════════════════════════════════════════════

def evaluate_single(
    question: str,
    answer: str,
    contexts: list[str],
    client,
    model: str = "deepseek-chat",
    ground_truth: str = "",
) -> dict:
    """对单条问答执行五项指标评测

    参数:
      - ground_truth: 基于完整文档的参考答案 (qa_generator 生成)。
                      用于上下文召回率评估，避免循环论证。
                      为空时回退使用 answer 作为召回率参照物 (旧行为)。
    """
    return {
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": ground_truth,
        "faithfulness": evaluate_faithfulness(question, answer, contexts, client, model),
        "context_relevancy": evaluate_context_relevancy(question, contexts, client, model),
        "answer_relevancy": evaluate_answer_relevancy(question, answer, client, model),
        "context_precision": evaluate_context_precision(question, contexts, client, model),
        "context_recall": evaluate_context_recall(
            question, contexts, client, model, ground_truth=ground_truth,
        ),
    }


def evaluate_batch(
    qa_pairs: list[dict],
    client,
    model: str = "deepseek-chat",
    progress_callback=None,
) -> list[dict]:
    """
    批量评测，qa_pairs 中每条包含: question, answer, contexts
    progress_callback(i, total) 用于 Streamlit 进度条
    """
    results = []
    total = len(qa_pairs)
    for i, qa in enumerate(qa_pairs):
        result = evaluate_single(
            question=qa["question"],
            answer=qa["answer"],
            contexts=qa["contexts"],
            client=client,
            model=model,
            ground_truth=qa.get("ground_truth", ""),
        )
        results.append(result)
        if progress_callback:
            progress_callback(i + 1, total)
    return results


def aggregate_scores(results: list[dict]) -> dict:
    """汇总多条评测结果，返回各指标均值"""
    if not results:
        return {}

    keys = ["faithfulness", "context_relevancy", "answer_relevancy", "context_precision", "context_recall"]
    agg = {}
    for key in keys:
        values = [r[key] for r in results]
        agg[key] = round(sum(values) / len(values), 4)
    agg["overall"] = round(sum(agg.values()) / len(keys), 4)
    return agg