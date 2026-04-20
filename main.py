import argparse
import sys
import os
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

import config
from loader import load_notes
from indexer import build_index, load_index, get_index_stats, incremental_update
from query import (
    create_query_engine, query, query_stream,
    generate_question, judge_answer, judge_answer_stream,
    parse_choice_answer, parse_judge_result,
)
from history import save_record, get_stats, format_stats


def init_index(notes_dir: Path, rebuild: bool = False) -> None:
    """扫描笔记目录并构建或更新向量索引。"""
    config.setup_settings()

    if not rebuild:
        updated = incremental_update(notes_dir)
        if updated is not None:
            stats = get_index_stats()
            print(f"增量更新完成，共 {stats['count']} 条记录")
            return
        stats = get_index_stats()
        print(f"笔记无变更，索引已是最新（共 {stats['count']} 条记录）")
        return

    try:
        documents = load_notes(notes_dir)
    except (FileNotFoundError, NotADirectoryError, ValueError) as e:
        print(f"错误: {e}")
        sys.exit(1)

    build_index(documents, rebuild=rebuild)
    stats = get_index_stats()
    print(f"索引构建完成，共 {stats['count']} 条记录")


def query_mode(index) -> None:
    """交互式 RAG 查询模式。"""
    query_engine = create_query_engine(index)
    print("\n=== 笔记查询 ===")
    print("输入问题查询笔记内容，输入 quit/exit 退出\n")

    while True:
        try:
            question = input("请输入问题: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见！")
            break

        if question.lower() in ("quit", "exit", "q"):
            print("再见！")
            break

        if not question:
            continue

        result = query_stream(query_engine, question)
        print()


def quiz_mode(index, quiz_type: str = "mix") -> None:
    """AI 出题、用户作答、AI 判题的交互模式。"""
    type_labels = {"fill": "填空题", "choice": "选择题", "judge": "判断题", "mix": "混合题型"}
    print(f"\n=== 笔记知识测验（{type_labels.get(quiz_type, '混合题型')}）===")
    print("AI 将根据笔记内容出题，你来回答，AI 判断对错。")
    print("输入 quit/exit 退出，输入 skip 跳过当前题目\n")

    score = 0
    total = 0

    while True:
        total += 1
        print(f"--- 第 {total} 题 ---")

        print("正在生成题目...")
        try:
            question_text, context, q_type, topic = generate_question(index, quiz_type)
        except Exception as e:
            print(f"出题出错: {e}")
            print("请检查网络连接和 API 配置。\n")
            continue

        type_hint = {"fill": "[填空]", "choice": "[选择]", "judge": "[判断]"}.get(q_type, "")

        if q_type == "choice":
            display_text = question_text
            answer_line_idx = display_text.find("答案")
            if answer_line_idx != -1:
                display_text = display_text[:answer_line_idx].rstrip()
            print(f"\n{type_hint} {display_text}\n")
            prompt_text = "请输入选项 (A/B/C/D): "
        else:
            print(f"\n{type_hint} {question_text}\n")
            prompt_text = "你的回答: "

        try:
            user_answer = input(prompt_text).strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见！")
            break

        if user_answer.lower() in ("quit", "exit", "q"):
            print(f"\n测验结束！得分: {score}/{total - 1}")
            break

        if user_answer.lower() == "skip":
            print("已跳过此题。\n")
            total -= 1
            continue

        if not user_answer:
            print("未输入回答，跳过此题。\n")
            total -= 1
            continue

        if q_type == "choice":
            correct_letter = parse_choice_answer(question_text)
            if correct_letter:
                user_letter = user_answer.upper()
                if len(user_letter) == 1 and user_letter in "ABCD":
                    if user_letter == correct_letter:
                        result = "正确"
                    else:
                        result = f"错误。正确答案是：{correct_letter}"
                else:
                    result = judge_answer_stream(index, question_text, user_answer, context)
            else:
                result = judge_answer_stream(index, question_text, user_answer, context)
        else:
            print("正在评判答案...")
            try:
                result = judge_answer_stream(index, question_text, user_answer, context)
            except Exception as e:
                print(f"判题出错: {e}\n")
                continue

        print(f"\n评判结果: {result}")

        is_correct = parse_judge_result(result) is True
        if is_correct:
            score += 1

        save_record(
            question=question_text,
            user_answer=user_answer,
            is_correct=is_correct,
            topic=topic,
            quiz_type=q_type,
        )

        print(f"当前得分: {score}/{total}\n")


def select_mode(index, quiz_type: str = "mix") -> None:
    """显示模式选择菜单。"""
    print("\n=== 笔记 RAG 系统 ===")
    print("请选择模式:")
    print("  1. 知识测验 (AI 出题，你回答)")
    print("  2. 笔记查询 (你提问，AI 回答)")

    while True:
        try:
            choice = input("\n请输入选项 (1/2): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n再见！")
            return

        if choice == "1":
            quiz_mode(index, quiz_type)
            return
        elif choice == "2":
            query_mode(index)
            return
        elif choice.lower() in ("quit", "exit", "q"):
            print("再见！")
            return
        else:
            print("无效选项，请输入 1 或 2")


def main():
    parser = argparse.ArgumentParser(
        description="本地笔记 RAG 系统 - 基于 LlamaIndex 和 Cloudflare Workers AI"
    )
    parser.add_argument(
        "--init",
        action="store_true",
        help="增量更新索引（仅处理变更文件）",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="强制全量重建索引",
    )
    parser.add_argument(
        "--notes-dir",
        type=str,
        default=None,
        help="指定笔记目录路径（默认: ./notes）",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="直接传入查询问题（非交互模式）",
    )
    parser.add_argument(
        "--quiz",
        action="store_true",
        help="直接进入知识测验模式",
    )
    parser.add_argument(
        "--quiz-type",
        type=str,
        choices=["fill", "choice", "judge", "mix"],
        default="mix",
        help="测验题型: fill=填空, choice=选择, judge=判断, mix=混合（默认）",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="查看测验统计信息",
    )
    args = parser.parse_args()

    notes_dir = Path(args.notes_dir) if args.notes_dir else config.NOTES_DIR

    if args.init or args.rebuild:
        init_index(notes_dir, rebuild=args.rebuild)
        return

    if args.stats:
        stats = get_stats()
        print(format_stats(stats))
        return

    config.setup_settings()

    index = load_index()
    if index is None:
        print("未找到现有索引，请先运行以下命令构建索引:")
        print(f"   python main.py --init --notes-dir {notes_dir}")
        sys.exit(1)

    if args.query:
        query_engine = create_query_engine(index)
        result = query(query_engine, args.query)
        print(result)
    elif args.quiz:
        quiz_mode(index, args.quiz_type)
    else:
        select_mode(index, args.quiz_type)


if __name__ == "__main__":
    main()
