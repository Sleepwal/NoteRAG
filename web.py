import gradio as gr
import config
from config import setup_settings
from indexer import load_index, build_index, get_index_stats, incremental_update
from loader import load_notes
from query import generate_question, judge_answer_stream, parse_choice_answer, parse_judge_result, get_available_topics
from history import save_record, get_stats, format_stats, get_wrong_records, format_wrong_records, get_due_reviews, format_due_reviews, update_review_schedule, export_to_csv, export_wrong_to_csv


index = None
chat_engine = None


def _ensure_index():
    """确保索引已加载，返回 index 实例或错误信息。"""
    global index
    if index is None:
        try:
            setup_settings()
            index = load_index()
            if index is None:
                return None, "未找到索引，请先在「索引管理」中构建索引"
        except Exception as e:
            return None, f"加载索引失败: {e}"
    return index, ""


def _ensure_chat_engine():
    """确保对话引擎已创建，返回 chat_engine 实例或错误信息。"""
    global chat_engine
    idx, err = _ensure_index()
    if idx is None:
        return None, err
    if chat_engine is None:
        try:
            from query import create_conversation_chain
            chat_engine = create_conversation_chain(idx)
        except Exception as e:
            return None, f"创建对话引擎失败: {e}"
    return chat_engine, ""


def fn_chat_query(message: str, history: list):
    """聊天式查询笔记内容（流式输出，支持多轮对话）。"""
    if not message.strip():
        yield history, ""
        return

    ce, err = _ensure_chat_engine()
    if ce is None:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": err})
        yield history, ""
        return

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})
    yield history, ""

    try:
        response = ce.stream_chat(message)
        answer_text = ""
        for chat_resp in response.chat_stream:
            token = chat_resp.delta or ""
            answer_text += token
            history[-1] = {"role": "assistant", "content": answer_text}
            yield history, ""

        source_files = set()
        if response.source_nodes:
            for node in response.source_nodes:
                file_name = node.node.metadata.get("file_name", "未知文件")
                source_files.add(file_name)
        if source_files:
            source_text = "\n\n来源:\n" + "\n".join(f"  - {f}" for f in sorted(source_files))
            answer_text += source_text
            history[-1] = {"role": "assistant", "content": answer_text}
            yield history, ""
    except Exception as e:
        history[-1] = {"role": "assistant", "content": f"查询出错: {e}"}
        yield history, ""


def fn_quiz_generate(quiz_type: str, topic: str) -> tuple[str, dict, gr.update, str]:
    """生成一道测试题，返回题目、状态、选项区域更新、评判结果清空。"""
    idx, err = _ensure_index()
    if idx is None:
        return "", {}, gr.update(visible=False, choices=[]), ""

    selected_topic = topic if topic and topic != "自动选择" else None
    q_text, context, q_type, used_topic = generate_question(idx, quiz_type, topic=selected_topic)
    type_hint = {"fill": "[填空]", "choice": "[选择]", "judge": "[判断]"}.get(q_type, "")
    state = {
        "question": q_text,
        "context": context,
        "q_type": q_type,
        "topic": used_topic,
    }

    if q_type == "choice":
        display_text = q_text
        answer_line_idx = display_text.find("答案")
        if answer_line_idx != -1:
            display_text = display_text[:answer_line_idx].rstrip()
        choice_radio = gr.update(visible=True, choices=["A", "B", "C", "D"], value=None)
        return f"{type_hint} {display_text}", state, choice_radio, ""
    else:
        choice_radio = gr.update(visible=False, choices=[])
        return f"{type_hint} {q_text}", state, choice_radio, ""


def fn_quiz_submit_text(user_answer: str, state: dict) -> tuple[str, str, dict]:
    """提交文本答案并判题，自动生成下一题。"""
    if not state or not user_answer.strip():
        return "", "请先生成题目并输入回答", state

    idx, err = _ensure_index()
    if idx is None:
        return "", err, state

    question = state["question"]
    context = state["context"]
    q_type = state["q_type"]
    topic = state["topic"]

    result = _judge(idx, question, user_answer, context, q_type, topic)
    return "", result, state


def fn_quiz_submit_choice(choice: str, state: dict) -> tuple[str, str, dict]:
    """提交选择题答案并判题。"""
    if not state or not choice:
        return "", "请先选择答案", state

    idx, err = _ensure_index()
    if idx is None:
        return "", err, state

    question = state["question"]
    context = state["context"]
    q_type = state["q_type"]
    topic = state["topic"]

    correct_letter = parse_choice_answer(question)
    if correct_letter and choice == correct_letter:
        result = "正确"
    elif correct_letter:
        result = f"错误。正确答案是：{correct_letter}"
    else:
        result = judge_answer_stream(idx, question, choice, context)

    save_record(
        question=question,
        user_answer=choice,
        is_correct=parse_judge_result(result) is True,
        topic=topic,
        quiz_type=q_type,
    )
    update_review_schedule(question, parse_judge_result(result) is True)
    return "", result, state


def _judge(idx, question, user_answer, context, q_type, topic) -> str:
    """判题并保存记录。"""
    result = judge_answer_stream(idx, question, user_answer, context)
    is_correct = parse_judge_result(result) is True if isinstance(result, str) else False
    save_record(
        question=question,
        user_answer=user_answer,
        is_correct=is_correct,
        topic=topic,
        quiz_type=q_type,
    )
    update_review_schedule(question, is_correct)
    return result


def fn_init(notes_dir: str, rebuild: bool) -> str:
    """构建或更新索引。"""
    global index, chat_engine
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
            chat_engine = None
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
                chat_engine = None
                return f"增量更新完成，共 {stats['count']} 条记录"
            else:
                return "笔记无变更，索引已是最新"
        except Exception as e:
            return f"更新失败: {e}"


def fn_load_topics() -> gr.update:
    """加载可用主题列表，更新下拉框选项。"""
    idx, err = _ensure_index()
    if idx is None:
        return gr.update(choices=["自动选择"], value="自动选择")
    try:
        topics = get_available_topics(idx)
        choices = ["自动选择"] + topics
        return gr.update(choices=choices, value="自动选择")
    except Exception:
        return gr.update(choices=["自动选择"], value="自动选择")


def fn_stats() -> str:
    """获取测验统计信息。"""
    stats = get_stats()
    return format_stats(stats)


def fn_batch_quiz(count: int, quiz_type: str, topic: str) -> str:
    """批量出题并自动评判，返回汇总结果。"""
    from query import generate_batch_questions

    idx, err = _ensure_index()
    if idx is None:
        return err

    count = max(1, min(int(count), 20))
    selected_topic = topic if topic and topic != "自动选择" else None

    try:
        questions = generate_batch_questions(idx, count, quiz_type, topic=selected_topic)
    except Exception as e:
        return f"出题出错: {e}"

    lines = [f"=== 批量测验（{count} 题） ===\n"]
    for i, (q_text, context, q_type, used_topic) in enumerate(questions, 1):
        type_hint = {"fill": "[填空]", "choice": "[选择]", "judge": "[判断]"}.get(q_type, "")
        if q_type == "choice":
            display_text = q_text
            answer_line_idx = display_text.find("答案")
            if answer_line_idx != -1:
                display_text = display_text[:answer_line_idx].rstrip()
            correct_letter = parse_choice_answer(q_text)
            answer_info = f"正确答案: {correct_letter}" if correct_letter else "（需AI判题）"
            lines.append(f"{i}. {type_hint} {display_text}")
            lines.append(f"   {answer_info}\n")
        else:
            lines.append(f"{i}. {type_hint} {q_text}\n")

        save_record(question=q_text, user_answer="", is_correct=False, topic=used_topic, quiz_type=q_type)

    return "\n".join(lines)


def fn_list_notes() -> list[str]:
    """列出笔记目录下的所有文件。"""
    notes_dir = config.NOTES_DIR
    if not notes_dir.exists():
        return ["笔记目录不存在"]
    files = []
    for ext in [".md", ".txt", ".pdf"]:
        files.extend(str(f.relative_to(notes_dir)) for f in sorted(notes_dir.rglob(f"*{ext}")))
    return files if files else ["目录中没有笔记文件"]


def fn_read_note(filename: str) -> str:
    """读取指定笔记文件的内容。"""
    if not filename or filename in ("笔记目录不存在", "目录中没有笔记文件"):
        return "请选择一个文件"
    notes_dir = config.NOTES_DIR
    filepath = notes_dir / filename
    if not filepath.exists() or not filepath.is_file():
        return f"文件不存在: {filename}"
    try:
        if filepath.suffix == ".pdf":
            from llama_index.readers.file import PDFReader
            reader = PDFReader()
            docs = reader.load_data(file=filepath)
            return "\n\n".join(doc.text for doc in docs if doc.text)
        else:
            return filepath.read_text(encoding="utf-8")
    except Exception as e:
        return f"读取失败: {e}"


def fn_search_notes(query_text: str) -> str:
    """在笔记中搜索内容。"""
    if not query_text.strip():
        return "请输入搜索关键词"
    idx, err = _ensure_index()
    if idx is None:
        return err
    try:
        from query import create_query_engine
        query_engine = create_query_engine(idx)
        response = query_engine.query(query_text)
        if not response or str(response).strip() == "Empty Response":
            return "未找到相关内容"
        result_parts = [f"搜索结果:\n{response.response}"]
        source_files = set()
        if response.source_nodes:
            for node in response.source_nodes:
                file_name = node.node.metadata.get("file_name", "未知文件")
                source_files.add(file_name)
        if source_files:
            result_parts.append("\n来源:")
            for f in sorted(source_files):
                result_parts.append(f"  - {f}")
        return "\n".join(result_parts)
    except Exception as e:
        return f"搜索出错: {e}"


with gr.Blocks(title="Note RAG - 笔记检索增强系统") as demo:
    gr.Markdown("# Note RAG - 本地笔记检索增强系统")

    with gr.Tabs():
        with gr.TabItem("笔记查询"):
            chatbot = gr.Chatbot(height=400)
            chat_input = gr.Textbox(placeholder="输入关于笔记的问题，按回车发送...", show_label=False)
            chat_input.submit(fn_chat_query, [chat_input, chatbot], [chatbot, chat_input])

        with gr.TabItem("知识测验"):
            quiz_state = gr.State({})
            with gr.Row():
                quiz_type_dd = gr.Dropdown(
                    label="题型",
                    choices=["mix", "fill", "choice", "judge"],
                    value="mix",
                    info="混合/填空/选择/判断",
                )
                topic_dd = gr.Dropdown(
                    label="主题",
                    choices=["自动选择"],
                    value="自动选择",
                    info="选择特定主题进行专项练习",
                )
                load_topics_btn = gr.Button("加载主题", size="sm")
                gen_btn = gr.Button("出题", variant="primary")

            with gr.Row():
                batch_count = gr.Number(label="批量题数", value=5, minimum=1, maximum=20, step=1)
                batch_btn = gr.Button("批量出题", variant="secondary")

            quiz_output = gr.Textbox(label="题目", lines=6)
            choice_radio = gr.Radio(
                choices=["A", "B", "C", "D"],
                label="选择答案",
                visible=False,
            )
            with gr.Row():
                answer_input = gr.Textbox(label="你的回答", placeholder="输入答案（选择题请点选上方选项）...")
                submit_btn = gr.Button("提交", variant="primary")
            judge_output = gr.Textbox(label="评判结果", lines=3)

            load_topics_btn.click(fn_load_topics, outputs=topic_dd)
            gen_btn.click(
                fn_quiz_generate,
                inputs=[quiz_type_dd, topic_dd],
                outputs=[quiz_output, quiz_state, choice_radio, judge_output],
            )
            batch_btn.click(
                fn_batch_quiz,
                inputs=[batch_count, quiz_type_dd, topic_dd],
                outputs=quiz_output,
            )
            submit_btn.click(
                fn_quiz_submit_text,
                inputs=[answer_input, quiz_state],
                outputs=[answer_input, judge_output, quiz_state],
            )
            choice_radio.change(
                fn_quiz_submit_choice,
                inputs=[choice_radio, quiz_state],
                outputs=[choice_radio, judge_output, quiz_state],
            )

        with gr.TabItem("笔记浏览"):
            with gr.Row():
                with gr.Column(scale=1):
                    notes_dd = gr.Dropdown(
                        label="笔记文件",
                        choices=[],
                        info="选择文件查看内容",
                    )
                    refresh_notes_btn = gr.Button("刷新文件列表")
                with gr.Column(scale=2):
                    note_search = gr.Textbox(label="搜索笔记", placeholder="输入关键词搜索...")
                    note_search_btn = gr.Button("搜索", variant="primary")
                    note_content = gr.Textbox(label="文件内容", lines=20, interactive=False)
            refresh_notes_btn.click(
                lambda: gr.update(choices=fn_list_notes()),
                outputs=notes_dd,
            )
            notes_dd.change(
                fn_read_note,
                inputs=notes_dd,
                outputs=note_content,
            )
            note_search_btn.click(
                fn_search_notes,
                inputs=note_search,
                outputs=note_content,
            )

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

            wrong_btn = gr.Button("查看错题本")
            wrong_output = gr.Textbox(label="错题回顾", lines=15)
            wrong_btn.click(
                lambda: format_wrong_records(get_wrong_records()),
                outputs=wrong_output,
            )

            review_btn = gr.Button("查看待复习题目")
            review_output = gr.Textbox(label="复习计划", lines=15)
            review_btn.click(
                lambda: format_due_reviews(get_due_reviews()),
                outputs=review_output,
            )

            with gr.Row():
                export_btn = gr.Button("导出全部记录 CSV")
                export_wrong_btn = gr.Button("导出错题 CSV")
            export_output = gr.Textbox(label="导出结果", lines=2)
            export_btn.click(
                lambda: export_to_csv(config.BASE_DIR / "quiz_history.csv"),
                outputs=export_output,
            )
            export_wrong_btn.click(
                lambda: export_wrong_to_csv(config.BASE_DIR / "wrong_answers.csv"),
                outputs=export_output,
            )


if __name__ == "__main__":
    demo.launch(
        server_name=config.WEB_HOST,
        server_port=config.WEB_PORT,
        theme=gr.themes.Soft(),
        css="""
            main.contain { max-width: 100% !important; padding: 0 24px !important; }
        """,
    )
