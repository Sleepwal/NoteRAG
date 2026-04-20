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
from indexer import build_index, load_index, get_index_stats
from query import create_query_engine, query, generate_question, judge_answer


def init_index(notes_dir: Path) -> None:
    """扫描笔记目录并构建向量索引。"""
    config.setup_settings()
    try:
        documents = load_notes(notes_dir)
    except (FileNotFoundError, NotADirectoryError, ValueError) as e:
        print(f"错误: {e}")
        sys.exit(1)

    build_index(documents)
    stats = get_index_stats()
    print(f"索引构建完成，共 {stats['count']} 条记录")


def quiz_mode(index) -> None:
    """AI 出题、用户作答、AI 判题的交互模式。"""
    print("\n=== 笔记知识测验 ===")
    print("AI 将根据笔记内容出题，你来回答，AI 判断对错。")
    print("输入 quit/exit 退出，输入 skip 跳过当前题目\n")

    score = 0
    total = 0

    while True:
        total += 1
        print(f"--- 第 {total} 题 ---")

        print("正在生成题目...")
        try:
            question_text, context = generate_question(index)
        except Exception as e:
            print(f"出题出错: {e}")
            print("请检查网络连接和 API 配置。\n")
            continue

        print(f"\n题目: {question_text}\n")

        try:
            user_answer = input("你的回答: ").strip()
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

        print("正在评判答案...")
        try:
            result = judge_answer(index, question_text, user_answer, context)
        except Exception as e:
            print(f"判题出错: {e}\n")
            continue

        print(f"\n评判结果: {result}")

        if result.startswith("正确"):
            score += 1

        print(f"当前得分: {score}/{total}\n")


def main():
    parser = argparse.ArgumentParser(
        description="本地笔记 RAG 系统 - 基于 LlamaIndex 和 Cloudflare Workers AI"
    )
    parser.add_argument(
        "--init",
        action="store_true",
        help="扫描笔记目录并构建/重建向量索引",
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
    args = parser.parse_args()

    notes_dir = Path(args.notes_dir) if args.notes_dir else config.NOTES_DIR

    if args.init:
        init_index(notes_dir)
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
    else:
        quiz_mode(index)


if __name__ == "__main__":
    main()
