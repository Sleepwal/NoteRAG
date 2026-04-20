import gradio as gr
from config import setup_settings
from indexer import load_index, build_index, get_index_stats, incremental_update
from loader import load_notes
from query import query_stream, generate_question, judge_answer_stream
from history import save_record, get_stats, format_stats


index = None


def _ensure_index():
    """确保索引已加载，返回 index 实例或错误信息。"""
    global index
    if index is None:
        try:
            setup_settings()
            index = load_index()
            if index is None:
                return None, "未找到索引，请先点击「构建索引」按钮"
        except Exception as e:
            return None, f"加载索引失败: {e}"
    return index, ""


def fn_query(question: str) -> str:
    """查询笔记内容。"""
    if not question.strip():
        return "请输入问题"
    idx, err = _ensure_index()
    if idx is None:
        return err

    from query import create_query_engine
    query_engine = create_query_engine(idx)
    result_parts = []
    query_stream(query_engine, question)
    response = query_engine.query(question)
    result_parts.append(response.response)

    source_files = set()
    if response.source_nodes:
        for node in response.source_nodes:
            file_name = node.node.metadata.get("file_name", "未知文件")
            source_files.add(file_name)
    if source_files:
        result_parts.append("\n\n来源:\n" + "\n".join(f"  - {f}" for f in sorted(source_files)))
    return "\n".join(result_parts)


def fn_quiz_generate(quiz_type: str) -> tuple[str, str]:
    """生成一道测试题。"""
    idx, err = _ensure_index()
    if idx is None:
        return "", err

    q_text, context, q_type, topic = generate_question(idx, quiz_type)
    type_hint = {"fill": "[填空]", "choice": "[选择]", "judge": "[判断]"}.get(q_type, "")
    state = {
        "question": q_text,
        "context": context,
        "q_type": q_type,
        "topic": topic,
    }
    return f"{type_hint} {q_text}", state


def fn_quiz_submit(user_answer: str, state: dict) -> tuple[str, str]:
    """提交答案并判题。"""
    if not state or not user_answer.strip():
        return "", "请先生成题目并输入回答"

    idx, err = _ensure_index()
    if idx is None:
        return "", err

    question = state["question"]
    context = state["context"]
    q_type = state["q_type"]
    topic = state["topic"]

    result = judge_answer_stream(idx, question, user_answer, context)
    is_correct = result.startswith("正确") if isinstance(result, str) else False
    save_record(
        question=question,
        user_answer=user_answer,
        is_correct=is_correct,
        topic=topic,
        quiz_type=q_type,
    )
    return result, state


def fn_init(notes_dir: str, rebuild: bool) -> str:
    """构建或更新索引。"""
    global index
    try:
        setup_settings()
    except Exception as e:
        return f"配置验证失败: {e}"

    notes_path = notes_dir.strip() or "./notes"

    if rebuild:
        try:
            documents = load_notes(notes_path)
            build_index(documents, rebuild=True)
            stats = get_index_stats()
            index = None
            return f"全量重建完成，共 {stats['count']} 条记录"
        except Exception as e:
            return f"构建失败: {e}"
    else:
        try:
            from pathlib import Path as P
            updated = incremental_update(P(notes_path))
            if updated is not None:
                stats = get_index_stats()
                index = None
                return f"增量更新完成，共 {stats['count']} 条记录"
            else:
                return "笔记无变更，索引已是最新"
        except Exception as e:
            return f"更新失败: {e}"


def fn_stats() -> str:
    """获取测验统计信息。"""
    stats = get_stats()
    return format_stats(stats)


with gr.Blocks(title="Note RAG - 笔记检索增强系统") as demo:
    gr.Markdown("# Note RAG - 本地笔记检索增强系统")

    with gr.Tabs():
        with gr.TabItem("笔记查询"):
            with gr.Row():
                query_input = gr.Textbox(label="你的问题", placeholder="输入关于笔记的问题...")
                query_btn = gr.Button("查询", variant="primary")
            query_output = gr.Textbox(label="回答", lines=8)
            query_btn.click(fn_query, inputs=query_input, outputs=query_output)

        with gr.TabItem("知识测验"):
            quiz_state = gr.State({})
            with gr.Row():
                quiz_type_dd = gr.Dropdown(
                    label="题型",
                    choices=["mix", "fill", "choice", "judge"],
                    value="mix",
                    info="混合/填空/选择/判断",
                )
                gen_btn = gr.Button("出题", variant="primary")

            quiz_output = gr.Textbox(label="题目", lines=3)
            with gr.Row():
                answer_input = gr.Textbox(label="你的回答", placeholder="输入答案...")
                submit_btn = gr.Button("提交", variant="primary")
            judge_output = gr.Textbox(label="评判结果", lines=4)

            gen_btn.click(fn_quiz_generate, inputs=quiz_type_dd, outputs=[quiz_output, quiz_state])
            submit_btn.click(fn_quiz_submit, inputs=[answer_input, quiz_state], outputs=[judge_output, quiz_state])

        with gr.TabItem("索引管理"):
            with gr.Row():
                notes_dir_input = gr.Textbox(value="./notes", label="笔记目录路径")
                rebuild_cb = gr.Checkbox(label="全量重建（不勾选为增量更新）")
                init_btn = gr.Button("构建/更新索引", variant="primary")
            init_output = gr.Textbox(label="状态", lines=2)
            init_btn.click(fn_init, inputs=[notes_dir_input, rebuild_cb], outputs=init_output)

        with gr.TabItem("测验统计"):
            stats_btn = gr.Button("查看统计", variant="primary")
            stats_output = gr.Textbox(label="统计信息", lines=10)
            stats_btn.click(fn_stats, outputs=stats_output)


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)
