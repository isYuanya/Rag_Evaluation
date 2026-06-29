"""
RAG 评测看板 — Streamlit Dashboard

功能:
  1. 文档管理: 上传 PDF → 自动构建索引
  2. RAG 对话: 交互式问答 (支持 3 种检索策略切换)
  3. 自动评测: 生成测试集 → 五项指标评估 → 雷达图
  4. 策略对比: 三种检索策略横向对比
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import time

# 将项目根目录加入 path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    LLM_MODEL,
    INDEX_PATH,
    CHUNKS_PATH,
    TOP_K,
    TEST_QA_COUNT,
)
from rag_pipeline import (
    load_pdf_text,
    chunk_text,
    build_index,
    save_artifacts,
    load_artifacts,
    retrieve_keyword,
    retrieve_semantic,
    retrieve_faiss,
    generate_answer,
    rag_query,
)
from evaluator import (
    evaluate_single,
    evaluate_batch,
    aggregate_scores,
)
from qa_generator import generate_qa_pairs

# ═══════════════════════════════════════════════════
# 页面配置
# ═══════════════════════════════════════════════════

st.set_page_config(
    page_title="RAG 评测看板",
    page_icon="📊",
    layout="wide",
)

st.title("📊 RAG 问答质量评测看板")

# ═══════════════════════════════════════════════════
# 初始化 Session State
# ═══════════════════════════════════════════════════

DEFAULTS = {
    "client": None,
    "chunks": [],
    "index": None,
    "qa_pairs": [],
    "eval_results": None,
    "eval_agg": None,
    "compare_results": None,
    "chat_history": [],
    "index_ready": False,
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ═══════════════════════════════════════════════════
# 侧边栏 — 配置 & 文档管理
# ═══════════════════════════════════════════════════

with st.sidebar:
    st.header("⚙️ 配置")

    # ── API 配置 ──
    api_key = st.text_input(
        "DeepSeek API Key",
        value=DEEPSEEK_API_KEY or "",
        type="password",
        placeholder="sk-...",
    )
    base_url = st.text_input("API Base URL", value=DEEPSEEK_BASE_URL or "https://api.deepseek.com")
    llm_model = st.text_input("Model", value=LLM_MODEL)

    if api_key:
        from openai import OpenAI
        if st.session_state.client is None:
            st.session_state.client = OpenAI(
                api_key=api_key,
                base_url=base_url,
            )
        st.success("✅ API 已就绪")
    else:
        st.warning("⚠️ 请填写 API Key")
        st.info("在项目根目录创建 .env 文件可自动加载")

    st.divider()

    # ── 文档管理 ──
    st.header("📄 文档管理")

    # 检查是否有已保存的索引
    saved_index_exists = INDEX_PATH.exists() and CHUNKS_PATH.exists()
    if saved_index_exists:
        st.info(f"已有索引: {CHUNKS_PATH.stat().st_size // 1024} KB")

    uploaded_file = st.file_uploader(
        "上传 PDF 文档",
        type=["pdf"],
        help="上传后自动切分并构建索引",
    )

    if uploaded_file is not None:
        if st.button("🔨 构建索引", use_container_width=True):
            with st.spinner("处理中..."):
                # 保存临时文件
                from config import DATA_DIR
                tmp_path = DATA_DIR / "_upload_temp.pdf"
                tmp_path.parent.mkdir(exist_ok=True)
                tmp_path.write_bytes(uploaded_file.read())

                # 提取文本 & 切分
                text = load_pdf_text(str(tmp_path))
                chunks = chunk_text(text)
                st.info(f"切分完成: {len(chunks)} 个片段")

                # 构建索引
                index, _ = build_index(chunks)
                save_artifacts(chunks, index)

                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.index_ready = True

                # 清理临时文件
                tmp_path.unlink(missing_ok=True)

            st.success(f"✅ 索引构建完成! {len(chunks)} 个片段已索引")

    elif saved_index_exists:
        if st.button("📂 加载已有索引", use_container_width=True):
            with st.spinner("加载中..."):
                index, chunks = load_artifacts()
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.index_ready = True
            st.success(f"✅ 已加载 {len(chunks)} 个片段")

    st.divider()

    # ── 状态概览 ──
    st.header("📈 状态")
    st.metric("文档片段", len(st.session_state.chunks))
    st.metric("索引状态", "✅ 就绪" if st.session_state.index_ready else "❌ 未就绪")
    if st.session_state.eval_agg:
        st.metric("综合评分", f"{st.session_state.eval_agg.get('overall', 0):.2f}")

# ═══════════════════════════════════════════════════
# 主区域 — Tabs
# ═══════════════════════════════════════════════════

tab1, tab2, tab3 = st.tabs(["💬 RAG 对话", "📊 自动评测", "🔬 策略对比"])

# ──────────────────────────────────────────────────
# Tab 1: RAG 对话
# ──────────────────────────────────────────────────

with tab1:
    st.subheader("RAG 问答测试")

    col_mode, col_k = st.columns([1, 1])
    with col_mode:
        retrieval_mode = st.selectbox(
            "检索策略",
            ["faiss", "semantic", "keyword"],
            format_func=lambda x: {"faiss": "FAISS 向量检索", "semantic": "语义相似度", "keyword": "关键词匹配"}[x],
        )
    with col_k:
        top_k = st.slider("检索数量 (Top-K)", 1, 10, TOP_K)

    # 聊天历史
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if "contexts" in msg and msg.get("contexts"):
                with st.expander("📎 检索到的上下文"):
                    for i, (ctx, score) in enumerate(zip(msg["contexts"], msg.get("context_scores", []))):
                        st.caption(f"#{i+1} (score: {score:.3f})")
                        st.text(ctx[:300] + ("..." if len(ctx) > 300 else ""))

    # 输入框
    if question := st.chat_input("输入问题..."):
        if not st.session_state.index_ready:
            st.error("请先在侧边栏上传 PDF 并构建/加载索引")
        elif not st.session_state.client:
            st.error("请先在侧边栏填写 API Key")
        else:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner("检索 + 生成中..."):
                    result = rag_query(
                        question=question,
                        chunks=st.session_state.chunks,
                        index=st.session_state.index,
                        client=st.session_state.client,
                        mode=retrieval_mode,
                        top_k=top_k,
                        model=llm_model,
                    )
                st.write(result["answer"])

                with st.expander("📎 检索到的上下文"):
                    for i, (ctx, score) in enumerate(zip(result["contexts"], result["context_scores"])):
                        st.caption(f"#{i+1} (score: {score:.3f})")
                        st.text(ctx[:300] + ("..." if len(ctx) > 300 else ""))

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": result["answer"],
                "contexts": result["contexts"],
                "context_scores": result["context_scores"],
            })

    # 清空
    if st.button("🗑️ 清空对话"):
        st.session_state.chat_history = []
        st.rerun()

# ──────────────────────────────────────────────────
# Tab 2: 自动评测
# ──────────────────────────────────────────────────

with tab2:
    st.subheader("自动化评测")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("### 测试集生成")
        num_questions = st.slider("测试问题数量", 3, 20, TEST_QA_COUNT)

        gen_btn = st.button("🤖 自动生成测试集", use_container_width=True,
                            disabled=not st.session_state.index_ready or not st.session_state.client)

        if gen_btn:
            with st.spinner(f"LLM 正在生成 {num_questions} 个测试问题..."):
                qa_pairs = generate_qa_pairs(
                    chunks=st.session_state.chunks,
                    client=st.session_state.client,
                    model=llm_model,
                    num_questions=num_questions,
                )
                st.session_state.qa_pairs = qa_pairs
            st.success(f"✅ 已生成 {len(qa_pairs)} 个测试问题")

        st.metric("当前测试集", f"{len(st.session_state.qa_pairs)} 题")

        st.markdown("### 评测控制")
        eval_btn = st.button("🚀 运行评测", use_container_width=True,
                             disabled=len(st.session_state.qa_pairs) == 0 or not st.session_state.client)

        if eval_btn:
            # 先用 FAISS 检索为每个问题获取上下文 + 生成答案
            with st.spinner("正在检索 + 生成答案..."):
                qa_with_context = []
                progress_bar = st.progress(0)

                for i, qa in enumerate(st.session_state.qa_pairs):
                    result = rag_query(
                        question=qa["question"],
                        chunks=st.session_state.chunks,
                        index=st.session_state.index,
                        client=st.session_state.client,
                        mode="faiss",
                        top_k=TOP_K,
                        model=llm_model,
                    )
                    qa_with_context.append({
                        "question": qa["question"],
                        "answer": result["answer"],
                        "contexts": result["contexts"],
                        "ground_truth": qa.get("ground_truth", ""),
                        "difficulty": qa.get("difficulty", "中等"),
                    })
                    progress_bar.progress((i + 1) / len(st.session_state.qa_pairs))

            # 运行评测
            with st.spinner("正在评测 (LLM-as-Judge)..."):
                eval_progress = st.progress(0)

                def update_progress(i, total):
                    eval_progress.progress(i / total)

                results = evaluate_batch(
                    qa_with_context,
                    client=st.session_state.client,
                    model=llm_model,
                    progress_callback=update_progress,
                )

                st.session_state.eval_results = results
                st.session_state.eval_agg = aggregate_scores(results)

            st.success("✅ 评测完成!")

    with col2:
        if st.session_state.eval_agg:
            st.markdown("### 📊 综合得分")

            agg = st.session_state.eval_agg
            metrics = ["faithfulness", "context_relevancy", "answer_relevancy", "context_precision", "context_recall"]

            # 雷达图
            labels = ["忠实度", "上下文相关性", "答案相关性", "上下文精度", "上下文召回率"]
            values = [agg.get(m, 0) for m in metrics]

            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=values + [values[0]],
                theta=labels + [labels[0]],
                fill='toself',
                name='RAG 系统',
                line=dict(color='#636EFA'),
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(range=[0, 1], tickformat=".0%")),
                height=400,
                margin=dict(l=40, r=40, t=20, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

            # 分数表
            st.markdown("### 📋 指标明细")
            df_metrics = pd.DataFrame({
                "指标": ["忠实度 (Faithfulness)", "上下文相关性 (Context Relevancy)",
                         "答案相关性 (Answer Relevancy)", "上下文精度 (Context Precision)",
                         "上下文召回率 (Context Recall)", "**综合评分**"],
                "分数": [
                    f"{agg.get('faithfulness', 0):.2%}",
                    f"{agg.get('context_relevancy', 0):.2%}",
                    f"{agg.get('answer_relevancy', 0):.2%}",
                    f"{agg.get('context_precision', 0):.2%}",
                    f"{agg.get('context_recall', 0):.2%}",
                    f"**{agg.get('overall', 0):.2%}**",
                ],
            })
            st.dataframe(df_metrics, use_container_width=True, hide_index=True)

            # 解读
            overall = agg.get("overall", 0)
            if overall >= 0.8:
                st.success("🟢 **优秀**: RAG 系统整体表现良好，各指标均衡")
            elif overall >= 0.6:
                st.warning("🟡 **良好**: 基本可用，建议针对性优化低分指标")
            else:
                st.error("🔴 **待改进**: 存在明显短板，建议检查检索策略和 prompt 设计")

        # 逐题明细
        if st.session_state.eval_results:
            st.markdown("### 📝 逐题得分明细")
            rows = []
            for i, r in enumerate(st.session_state.eval_results):
                rows.append({
                    "编号": i + 1,
                    "问题": r["question"][:50] + "...",
                    "忠实度": f"{r['faithfulness']:.2%}",
                    "上下文相关性": f"{r['context_relevancy']:.2%}",
                    "答案相关性": f"{r['answer_relevancy']:.2%}",
                    "精度": f"{r['context_precision']:.2%}",
                    "召回率": f"{r['context_recall']:.2%}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ──────────────────────────────────────────────────
# Tab 3: 策略对比
# ──────────────────────────────────────────────────

with tab3:
    st.subheader("检索策略对比")
    st.markdown("对三种检索策略（关键词 / 语义 / FAISS）进行相同测试集的横向对比")

    compare_btn = st.button(
        "🔬 开始对比评测",
        disabled=len(st.session_state.qa_pairs) == 0 or not st.session_state.client,
    )

    if compare_btn:
        qa_pairs = st.session_state.qa_pairs
        modes = ["keyword", "semantic", "faiss"]
        mode_labels = {"keyword": "关键词匹配", "semantic": "语义相似度", "faiss": "FAISS 向量检索"}

        compare_data = {mode: {"scores": [], "latency": []} for mode in modes}

        st.info(f"正在对 {len(qa_pairs)} 个问题 × 3 种策略 = {len(qa_pairs) * 3} 次评测...")

        overall_progress = st.progress(0)
        total_steps = len(qa_pairs) * len(modes)
        step = 0

        for mode in modes:
            st.markdown(f"#### 🔄 正在评测: {mode_labels[mode]}")

            mode_results = []
            mode_progress = st.progress(0)

            for i, qa in enumerate(qa_pairs):
                t_start = time.time()

                result = rag_query(
                    question=qa["question"],
                    chunks=st.session_state.chunks,
                    index=st.session_state.index,
                    client=st.session_state.client,
                    mode=mode,
                    top_k=TOP_K,
                    model=llm_model,
                )
                latency = time.time() - t_start
                compare_data[mode]["latency"].append(latency)

                # 评测这一条
                eval_r = evaluate_single(
                    question=qa["question"],
                    answer=result["answer"],
                    contexts=result["contexts"],
                    client=st.session_state.client,
                    model=llm_model,
                    ground_truth=qa.get("ground_truth", ""),
                )
                mode_results.append(eval_r)

                step += 1
                mode_progress.progress((i + 1) / len(qa_pairs))
                overall_progress.progress(step / total_steps)

            agg = aggregate_scores(mode_results)
            compare_data[mode]["agg"] = agg
            st.success(f"✅ {mode_labels[mode]} | 综合: {agg.get('overall', 0):.2%} | 平均延迟: {sum(compare_data[mode]['latency'])/len(compare_data[mode]['latency']):.2f}s")

        st.session_state.compare_results = compare_data

    # 展示对比结果
    if st.session_state.compare_results:
        data = st.session_state.compare_results

        st.markdown("---")
        st.markdown("### 📊 策略对比结果")

        # 雷达图 — 三策略叠加
        st.markdown("#### 质量雷达图对比")
        metrics = ["faithfulness", "context_relevancy", "answer_relevancy", "context_precision", "context_recall"]
        labels = ["忠实度", "上下文相关性", "答案相关性", "上下文精度", "上下文召回率"]
        colors = {"keyword": "#EF553B", "semantic": "#FFA15A", "faiss": "#636EFA"}

        fig = go.Figure()
        for mode in ["keyword", "semantic", "faiss"]:
            if "agg" in data[mode]:
                values = [data[mode]["agg"].get(m, 0) for m in metrics]
                fig.add_trace(go.Scatterpolar(
                    r=values + [values[0]],
                    theta=labels + [labels[0]],
                    fill='toself',
                    name={"keyword": "关键词匹配", "semantic": "语义相似度", "faiss": "FAISS 向量检索"}[mode],
                    line=dict(color=colors[mode]),
                ))
        fig.update_layout(
            polar=dict(radialaxis=dict(range=[0, 1], tickformat=".0%")),
            height=450,
            margin=dict(l=40, r=40, t=20, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        # 柱状图对比
        st.markdown("#### 各指标柱状图对比")
        df_bar = []
        for mode in ["keyword", "semantic", "faiss"]:
            if "agg" in data[mode]:
                for m, label in zip(metrics, labels):
                    df_bar.append({
                        "策略": {"keyword": "关键词", "semantic": "语义", "faiss": "FAISS"}[mode],
                        "指标": label,
                        "分数": data[mode]["agg"].get(m, 0),
                    })
        if df_bar:
            fig_bar = px.bar(
                pd.DataFrame(df_bar),
                x="指标", y="分数", color="策略", barmode="group",
                color_discrete_map=colors,
                text_auto=".0%",
            )
            fig_bar.update_layout(yaxis=dict(range=[0, 1], tickformat=".0%"), height=400)
            st.plotly_chart(fig_bar, use_container_width=True)

        # 延迟对比
        st.markdown("#### 平均延迟对比")
        df_lat = pd.DataFrame({
            "策略": ["关键词匹配", "语义相似度", "FAISS 向量检索"],
            "平均延迟 (秒)": [
                sum(data["keyword"]["latency"]) / max(len(data["keyword"]["latency"]), 1),
                sum(data["semantic"]["latency"]) / max(len(data["semantic"]["latency"]), 1),
                sum(data["faiss"]["latency"]) / max(len(data["faiss"]["latency"]), 1),
            ],
        })
        st.dataframe(df_lat, use_container_width=True, hide_index=True)

        # 汇总表
        st.markdown("#### 综合对比表")
        df_summary = pd.DataFrame({
            "指标": ["忠实度", "上下文相关性", "答案相关性", "上下文精度", "上下文召回率", "**综合评分**", "平均延迟"],
            "关键词匹配": [
                f"{data['keyword']['agg'].get('faithfulness', 0):.2%}",
                f"{data['keyword']['agg'].get('context_relevancy', 0):.2%}",
                f"{data['keyword']['agg'].get('answer_relevancy', 0):.2%}",
                f"{data['keyword']['agg'].get('context_precision', 0):.2%}",
                f"{data['keyword']['agg'].get('context_recall', 0):.2%}",
                f"**{data['keyword']['agg'].get('overall', 0):.2%}**",
                f"{sum(data['keyword']['latency'])/max(len(data['keyword']['latency']),1):.2f}s",
            ],
            "语义相似度": [
                f"{data['semantic']['agg'].get('faithfulness', 0):.2%}",
                f"{data['semantic']['agg'].get('context_relevancy', 0):.2%}",
                f"{data['semantic']['agg'].get('answer_relevancy', 0):.2%}",
                f"{data['semantic']['agg'].get('context_precision', 0):.2%}",
                f"{data['semantic']['agg'].get('context_recall', 0):.2%}",
                f"**{data['semantic']['agg'].get('overall', 0):.2%}**",
                f"{sum(data['semantic']['latency'])/max(len(data['semantic']['latency']),1):.2f}s",
            ],
            "FAISS 向量检索": [
                f"{data['faiss']['agg'].get('faithfulness', 0):.2%}",
                f"{data['faiss']['agg'].get('context_relevancy', 0):.2%}",
                f"{data['faiss']['agg'].get('answer_relevancy', 0):.2%}",
                f"{data['faiss']['agg'].get('context_precision', 0):.2%}",
                f"{data['faiss']['agg'].get('context_recall', 0):.2%}",
                f"**{data['faiss']['agg'].get('overall', 0):.2%}**",
                f"{sum(data['faiss']['latency'])/max(len(data['faiss']['latency']),1):.2f}s",
            ],
        })
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        # 结论
        st.markdown("---")
        st.markdown("### 📝 分析结论")

        # 找出最优策略
        best_mode = max(
            ["keyword", "semantic", "faiss"],
            key=lambda m: data[m].get("agg", {}).get("overall", 0)
        )
        best_name = {"keyword": "关键词匹配", "semantic": "语义相似度", "faiss": "FAISS 向量检索"}[best_mode]

        worst_mode = min(
            ["keyword", "semantic", "faiss"],
            key=lambda m: data[m].get("agg", {}).get("overall", 0)
        )

        best_latency = min(
            ["keyword", "semantic", "faiss"],
            key=lambda m: sum(data[m]["latency"]) / max(len(data[m]["latency"]), 1)
        )
        best_lat_name = {"keyword": "关键词匹配", "semantic": "语义相似度", "faiss": "FAISS 向量检索"}[best_latency]

        st.success(f"🏆 **综合最优**: {best_name} (综合评分 {data[best_mode]['agg'].get('overall', 0):.2%})")
        st.info(f"⚡ **速度最快**: {best_lat_name} (平均 {sum(data[best_latency]['latency'])/max(len(data[best_latency]['latency']),1):.2f}s)")

        # 检索质量 vs 速度 分析
        st.markdown(
            f"""
            | 对比维度 | 关键词匹配 | 语义相似度 | FAISS 向量检索 |
            |----------|-----------|-----------|---------------|
            | 原理 | 字符串匹配 | 余弦相似度 (暴力) | L2 距离 (索引加速) |
            | 语义理解 | ❌ 无 | ✅ 强 | ✅ 强 |
            | 大规模速度 | ⚡ 快 | 🐢 慢 (O(n)) | ⚡ 快 (近似 O(log n)) |
            | 适合场景 | 术语精确匹配 | < 1000 条测试/原型 | 生产环境 |
            """
        )

st.markdown("---")
st.caption("RAG Evaluation Dashboard — built with Streamlit + DeepSeek + FAISS")