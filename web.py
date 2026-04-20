import gradio as gr
import config
from config import setup_settings
from indexer import load_index, build_index, get_index_stats, incremental_update
from loader import load_notes
from query import generate_question, judge_answer_stream, parse_choice_answer, parse_judge_result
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
                return None, "未找到索引，请先在「索引管理」中构建索引"
        except Exception as e:
            return None, f"加载索引失败: {e}"
    return index, ""


def fn_chat_query(message: str, history: list) -> tuple[list, str]:
    """聊天式查询笔记内容。"""
    if not message.strip():
        return history, ""
    idx, err = _ensure_index()
    if idx is None:
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": err})
        return history, ""

    from query import create_query_engine, query
    answer = query(create_query_engine(idx), message)

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    return history, ""


def fn_quiz_generate(quiz_type: str) -> tuple[str, dict, gr.update, str]:
    """生成一道测试题，返回题目、状态、选项区域更新、评判结果清空。"""
    idx, err = _ensure_index()
    if idx is None:
        return "", {}, gr.update(visible=False, choices=[]), ""

    q_text, context, q_type, topic = generate_question(idx, quiz_type)
    type_hint = {"fill": "[填空]", "choice": "[选择]", "judge": "[判断]"}.get(q_type, "")
    state = {
        "question": q_text,
        "context": context,
        "q_type": q_type,
        "topic": topic,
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
    return result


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
                gen_btn = gr.Button("出题", variant="primary")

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

            gen_btn.click(
                fn_quiz_generate,
                inputs=quiz_type_dd,
                outputs=[quiz_output, quiz_state, choice_radio, judge_output],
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
    demo.launch(server_name=config.WEB_HOST, server_port=config.WEB_PORT)
