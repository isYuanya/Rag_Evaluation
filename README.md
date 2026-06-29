# 📊 RAG 问答质量评测看板

> 基于 LLM-as-Judge 的 RAG 系统自动化评测平台  
> 上传 PDF → 自动评测 → 策略对比 → 可视化看板

---

## 功能概览

| 模块 | 说明 |
|------|------|
| **文档管理** | 上传 PDF → 自动切分 → 构建 FAISS 索引 |
| **RAG 对话** | 交互式问答，支持 3 种检索策略实时切换 |
| **自动评测** | LLM 生成测试集 → 5 项指标评测 → 雷达图 |
| **策略对比** | 关键词 vs 语义 vs FAISS 横向对比 (质量 + 延迟) |

## 五项评测指标

| 指标 | 说明 | 评测依赖 |
|------|------|----------|
| **上下文召回率** (Context Recall) | 检索是否遗漏了参考答案中的关键信息 | question + contexts + **ground_truth** |
| **忠实度** (Faithfulness) | 答案是否严格基于上下文 (无幻觉，方向: answer→contexts) | question + answer + contexts |
| **上下文相关性** (Context Relevancy) | 检索到的文档片段是否与问题相关 | question + contexts |
| **答案相关性** (Answer Relevancy) | 答案是否直接回应了用户问题 (不看 contexts) | question + answer |
| **上下文精度** (Context Precision) | 相关片段是否排在检索结果高位 | question + contexts |

> **设计要点**: 上下文召回率使用 `qa_generator` 生成的 `ground_truth`（全文档视角的参考答案）作为参照物，而非 RAG 生成的 `answer`（受限于检索结果）。这避免了循环论证——若用 answer 评估检索覆盖度，则检索遗漏的信息不会出现在 answer 中，评测永远无法发现遗漏。
> 
> 所有指标均通过 `evaluator.py` 的 `_score_with_llm()` 方法调用 DeepSeek LLM 打分，输出 0~1 分数。

---

## 界面展示

### Tab 2 — 自动评测 (核心功能)

评测流程：自动生成测试集 → RAG 检索 + 生成答案 → LLM-as-Judge 五项指标打分 → 可视化。

#### 雷达图：五项指标一目了然

![雷达图](screenshots/radar_single.png)

- 五个维度越接近外圈（1.0）越好
- 由 `aggregate_scores()` 对所有测试题取均值后喂给 `plotly.graph_objects.Scatterpolar`
- 代码位置：`app.py` L333–L347（与 `app.py` 完全一致的 Plotly 代码生成）

#### 指标明细 & 逐题得分

| 指标明细 | 逐题得分 |
|----------|----------|
| ![指标表](screenshots/metrics_table.png) | ![逐题](screenshots/detail_scores.png) |

- **左图（指标明细）**：六项分数一览，综合评分 ≥ 0.8 显示绿色"优秀"，0.6~0.8 黄色"良好"，< 0.6 红色"待改进"（`app.py` L367–L373）
- **右图（逐题明细）**：每道测试题的五项得分，用于定位低分题目（`app.py` L376–L389）

#### 数据流

```
qa_generator.generate_qa_pairs()
  → 逐题 rag_query(mode="faiss") → 检索 + LLM 生成答案
  → evaluator.evaluate_batch()   → _score_with_llm() × 5 项指标
  → evaluator.aggregate_scores() → 均值聚合
  → session_state.eval_agg       → 雷达图 + 明细表
```

---

### Tab 3 — 策略对比

对同一批测试题，分别用 **关键词匹配 / 语义相似度 / FAISS 向量检索** 三种策略跑完整 RAG 流程，横向对比质量 + 延迟。

#### 雷达图叠加对比

![雷达图对比](screenshots/radar_compare.png)

- 三策略雷达图叠加在同一坐标系，直观看到 FAISS 在各维度全面领先（`app.py` L471–L487）
- 图表数据来自 `st.session_state.compare_results[mode]["agg"]`，即每策略的 `aggregate_scores()` 结果

#### 柱状图分组对比

![柱状图](screenshots/bar_compare.png)

- 每个指标三策略并排对比，使用 `plotly.express.bar(barmode="group")`（`app.py` L501–L508）
- 柱状图高度即该策略在该指标的平均分

#### 延迟对比

![延迟](screenshots/latency.png)

- 数据来源：`app.py` L424–L436 — 每次 `rag_query()` 前后 `time.time()` 差值
- 语义检索最慢：暴力计算所有 chunk 的余弦相似度（O(n)）；FAISS 有索引加速；关键词纯字符串匹配最快
- 渲染代码：`app.py` L510–L520

#### 综合对比总表

![综合表](screenshots/summary_table.png)

- 将三策略的五项指标 + 平均延迟汇总到一张表（`app.py` L524–L554）
- 自动标注最优策略和最快策略（`app.py` L560–L579）

---

### Tab 1 — RAG 交互对话

![对话示例](screenshots/chat_example.png)

- 侧边栏选择检索策略（FAISS / 语义 / 关键词）和 Top-K 数量
- 展示 AI 回答 + 展开可查看检索到的上下文片段及相似度分数
- 对话历史存储在 `st.session_state.chat_history`（`app.py` L196–L239）

---

## 流程图

```
📄 PDF 文件
    │
    │  load_pdf_text()
    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  config.py — 全局参数                                                        │
│                                                                             │
│  CHUNK_SIZE=300  CHUNK_OVERLAP=50  TOP_K=3  LLM_MODEL="deepseek-chat"       │
│  INDEX_PATH → data/knowledge.index    CHUNKS_PATH → data/chunks.pkl          │
└─────────────────────────────────────────────────────────────────────────────┘
    │
    │  load_pdf_text() → text: str
    │  chunk_text()    → chunks: list[str]
    │  build_index()   → index: faiss.IndexFlatL2    embeddings: np.ndarray
    │  save_artifacts()
    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  ① 文档预处理与索引 — rag_pipeline.py                                        │
│                                                                             │
│  load_pdf_text()    pypdf 提取纯文本                                         │
│  chunk_text()       滑动窗口切分, 输出 chunks: list[str]                      │
│  get_embedding_model()  懒加载 SentenceTransformer                           │
│  build_index()      chunks → encode() → embeddings → FAISS IndexFlatL2      │
│  save_artifacts()   写磁盘: chunks.pkl (pickle) + knowledge.index (faiss)    │
│  load_artifacts()   读磁盘: 恢复 index + chunks (用于已有索引场景)             │
└──────────────────────┬──────────────────────────────────────────────────────┘
                       │
                       │  index: faiss.IndexFlatL2    chunks: list[str]
                       │
     ┌─────────────────┼─────────────────┬──────────────────────┐
     │                 │                 │                      │
     ▼                 ▼                 ▼                      ▼
┌────────────┐  ┌────────────┐  ┌──────────────────┐  ┌──────────────────┐
│ 关键词匹配   │  │ 语义相似度  │  │  FAISS 向量检索   │  │  LLM 生成答案     │
│            │  │            │  │                  │  │                  │
│ retrieve_  │  │ retrieve_  │  │ retrieve_faiss() │  │ generate_answer()│
│ keyword()  │  │ semantic() │  │                  │  │                  │
│            │  │            │  │ query → encode()  │  │ contexts +       │
│ 正则分词    │  │ encode()   │  │ → index.search() │  │ question →       │
│ 命中+密度   │  │ cos_sim()  │  │ → L2距离→相似度  │  │ DeepSeek API     │
│ 打分       │  │ 暴力排序    │  │                  │  │ → answer: str    │
└─────┬──────┘  └─────┬──────┘  └────────┬─────────┘  └────────┬─────────┘
      │               │                  │                      │
      │               │                  │                      │
      └───────────────┴──────────────────┘                      │
                      │                                         │
                      ▼                                         │
           [{chunk: str, score: float}, ...]                    │
           top-K 上下文片段 (默认 K=3)                            │
                      │                                         │
                      └──────────────────┬──────────────────────┘
                                         │
                                         ▼
                              rag_query() 统一入口
                              返回: {
                                question: str,
                                contexts: list[str],
                                context_scores: list[float],
                                answer: str,
                                mode: "keyword"|"semantic"|"faiss"
                              }
                                         │
         ┌───────────────────────────────┼───────────────────────────────┐
         │                               │                               │
         ▼                               ▼                               ▼
┌─────────────────────┐    ┌─────────────────────────┐    ┌─────────────────────────┐
│  ② RAG 对话           │    │  ③ 测试集生成             │    │  ④ 策略对比              │
│  app.py Tab1         │    │  qa_generator.py        │    │  app.py Tab3            │
│                     │    │                         │    │                         │
│  session_state:      │    │  generate_qa_pairs()     │    │  同一批 qa_pairs        │
│  .chat_history       │    │  chunks → LLM 阅读       │    │  × 3 种检索策略         │
│  [{role, content,    │    │  → 生成多样化问题        │    │  → 各自 rag_query()    │
│    contexts, ...}]   │    │                         │    │  → 各自 evaluate_       │
│                     │    │  返回:                   │    │    single()             │
│  rag_query() →       │    │  [{question,            │    │  → 记录 latency         │
│  展示答案+上下文      │    │    ground_truth,        │    │                         │
│                     │    │    difficulty}]          │    │  compare_results:       │
│                     │    │                         │    │  {keyword/semantic/     │
│                     │    │  → 存入 session_state    │    │   faiss: {agg,          │
│                     │    │    .qa_pairs             │    │           latency[]}}    │
└─────────────────────┘    └────────────┬────────────┘    └────────────┬────────────┘
         │                              │                              │
         │                              ▼                              │
         │               ┌──────────────────────────────────┐         │
         │               │  ⑤ LLM-as-Judge 评测 — evaluator.py │         │
         │               │                                  │         │
         │               │  evaluate_single() 对单条打分:     │         │
         │               │  ┌──────────────────────────────┐ │         │
         │               │  │ evaluate_faithfulness()       │ │         │
         │               │  │   (question, answer, contexts) │ │         │
         │               │  │   → faithfulness: float 0~1   │ │         │
         │               │  │                              │ │         │
         │               │  │ evaluate_context_relevancy()  │ │         │
         │               │  │   (question, contexts)        │ │         │
         │               │  │   → context_relevancy: float  │ │         │
         │               │  │                              │ │         │
         │               │  │ evaluate_answer_relevancy()   │ │         │
         │               │  │   (question, answer)          │ │         │
         │               │  │   → answer_relevancy: float   │ │         │
         │               │  │                              │ │         │
         │               │  │ evaluate_context_precision()  │ │         │
         │               │  │   (question, contexts)        │ │         │
         │               │  │   → context_precision: float  │ │         │
         │               │  │                              │ │         │
         │               │  │ evaluate_context_recall()     │ │         │
         │               │  │   (question, contexts,         │ │         │
         │               │  │    ground_truth)  ← 全文档视角  │ │         │
         │               │  │   → context_recall: float     │ │         │
         │               │  └──────────────────────────────┘ │         │
         │               │                                  │         │
         │               │  evaluate_batch() 批量评测         │         │
         │               │  aggregate_scores() 汇总:         │         │
         │               │  → {faithfulness, context_        │         │
         │               │     relevancy, answer_relevancy,  │         │
         │               │     context_precision,            │         │
         │               │     context_recall, overall}      │         │
         │               │                                  │         │
         │               │  → 存入 session_state             │         │
         │               │    .eval_results + .eval_agg      │         │
         │               └──────────────┬───────────────────┘         │
         │                              │                              │
         │                              ▼                              │
         │               ┌──────────────────────────────────┐         │
         │               │  ⑥ 可视化看板 — app.py Tab2/3      │◄────────┘
         │               │                                  │
         │               │  session_state.eval_agg           │
         │               │  → Plotly 雷达图 (5维度)           │
         │               │  → 逐题得分明细表 (DataFrame)       │
         │               │                                  │
         │               │  session_state.compare_results    │
         │               │  → 三策略雷达图叠加                │
         │               │  → 柱状图 (分组对比)               │
         │               │  → 延迟对比表 + 综合结论            │
         │               └──────────────────────────────────┘
```

> **核心数据流**: `PDF → text → chunks → embeddings → FAISS index → retrieve → contexts → DeepSeek → answer → LLM-as-Judge → scores → Plotly`

---

## 快速开始

### 1. 安装依赖

```bash
cd rag_evaluation
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
cp .env.example .env
# 编辑 .env 填入你的 DeepSeek API Key
```

### 3. 启动看板

```bash
streamlit run app.py
```

### 4. 使用流程

1. 侧边栏填写 API Key → 上传 PDF → 构建索引
2. **RAG 对话** tab: 体验三种检索策略
3. **自动评测** tab: 生成测试集 → 运行评测 → 查看雷达图
4. **策略对比** tab: 对比三种策略的质量和延迟

## 项目结构

```
rag_evaluation/
├── app.py              # Streamlit 看板主入口 (3 个 Tab)
├── config.py           # 全局配置 (路径、模型、参数)
├── rag_pipeline.py     # RAG 管道 (文档处理 / 3 种检索 / LLM 生成)
├── evaluator.py        # 评测引擎 (5 项指标 / LLM-as-Judge)
├── qa_generator.py     # 测试问答对自动生成器
├── requirements.txt    # Python 依赖
├── .env.example        # 环境变量模板
├── data/               # 索引和片段持久化目录
│   ├── knowledge.pdf
│   ├── knowledge.index
│   └── chunks.pkl
├── screenshots/        # 界面截图 (README 引用)
│   ├── radar_single.png
│   ├── metrics_table.png
│   ├── detail_scores.png
│   ├── radar_compare.png
│   ├── bar_compare.png
│   ├── latency.png
│   ├── summary_table.png
│   └── chat_example.png
└── README.md
```

## 技术栈

- **RAG 管道**: FAISS + Sentence-Transformers + pypdf
- **LLM**: DeepSeek API (OpenAI-compatible SDK)
- **评测**: LLM-as-Judge 自动评分 (evaluator.py: `_score_with_llm()`)
- **前端**: Streamlit + Plotly (雷达图 / 柱状图 / 表格)
- **数据处理**: pandas + numpy