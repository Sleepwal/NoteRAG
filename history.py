import json
from datetime import datetime, timedelta
from pathlib import Path
import config
from logger import get_logger

log = get_logger("history")


HISTORY_FILE = config.BASE_DIR / "quiz_history.json"
MAX_HISTORY_RECORDS = 1000


def _archive_if_needed(history: list[dict]) -> None:
    """当历史记录超过上限时，将旧记录归档。"""
    if len(history) <= MAX_HISTORY_RECORDS:
        return
    archive_dir = config.BASE_DIR
    archive_file = archive_dir / f"quiz_history_archive_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    old_records = history[: len(history) - MAX_HISTORY_RECORDS]
    try:
        with open(archive_file, "w", encoding="utf-8") as f:
            json.dump(old_records, f, ensure_ascii=False, indent=2)
        log.info("归档 %d 条旧记录到 %s", len(old_records), archive_file.name)
    except OSError as e:
        log.warning("归档历史记录失败: %s", e)


def _ensure_history_file() -> None:
    """确保历史记录文件存在。"""
    if not HISTORY_FILE.exists():
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump([], f, ensure_ascii=False)


def load_history() -> list[dict]:
    """加载所有测验历史记录。

    Returns:
        历史记录列表，每条包含 question, user_answer, is_correct, topic, quiz_type, timestamp
    """
    if not HISTORY_FILE.exists():
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


def save_record(
    question: str,
    user_answer: str,
    is_correct: bool,
    topic: str = "",
    quiz_type: str = "",
) -> None:
    """保存一条测验记录。

    Args:
        question: 测试问题
        user_answer: 用户回答
        is_correct: 是否正确
        topic: 相关主题
        quiz_type: 题型 (fill/choice/judge)
    """
    _ensure_history_file()
    history = load_history()
    record = {
        "question": question,
        "user_answer": user_answer,
        "is_correct": is_correct,
        "topic": topic,
        "quiz_type": quiz_type,
        "timestamp": datetime.now().isoformat(),
    }
    history.append(record)
    _archive_if_needed(history)
    history = history[-MAX_HISTORY_RECORDS:]
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    log.debug("保存测验记录: %s -> %s", record["quiz_type"], "正确" if is_correct else "错误")


def get_stats() -> dict:
    """计算测验统计数据。

    Returns:
        包含总题数、正确率、各题型统计、薄弱主题的字典
    """
    history = load_history()
    if not history:
        return {
            "total": 0,
            "correct": 0,
            "accuracy": 0.0,
            "by_type": {},
            "weak_topics": [],
        }

    total = len(history)
    correct = sum(1 for r in history if r.get("is_correct"))
    accuracy = correct / total if total > 0 else 0.0

    by_type: dict[str, dict] = {}
    for r in history:
        qt = r.get("quiz_type", "unknown")
        if qt not in by_type:
            by_type[qt] = {"total": 0, "correct": 0}
        by_type[qt]["total"] += 1
        if r.get("is_correct"):
            by_type[qt]["correct"] += 1

    topic_stats: dict[str, dict] = {}
    for r in history:
        topic = r.get("topic", "未知")
        if not topic:
            topic = "未知"
        if topic not in topic_stats:
            topic_stats[topic] = {"total": 0, "correct": 0}
        topic_stats[topic]["total"] += 1
        if r.get("is_correct"):
            topic_stats[topic]["correct"] += 1

    weak_topics = sorted(
        [
            {"topic": t, "accuracy": s["correct"] / s["total"], "total": s["total"]}
            for t, s in topic_stats.items()
            if s["total"] >= 2 and s["correct"] / s["total"] < 0.6
        ],
        key=lambda x: x["accuracy"],
    )

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "by_type": by_type,
        "weak_topics": weak_topics,
    }


def format_stats(stats: dict) -> str:
    """将统计数据格式化为可读字符串。

    Args:
        stats: get_stats() 返回的统计字典

    Returns:
        格式化的统计信息字符串
    """
    if stats["total"] == 0:
        return "暂无测验记录。"

    lines = []
    lines.append(f"=== 测验统计 ===")
    lines.append(f"总题数: {stats['total']}")
    lines.append(f"正确数: {stats['correct']}")
    lines.append(f"正确率: {stats['accuracy']:.1%}")

    type_labels = {"fill": "填空题", "choice": "选择题", "judge": "判断题", "unknown": "未知"}
    if stats["by_type"]:
        lines.append("\n各题型统计:")
        for qt, s in stats["by_type"].items():
            label = type_labels.get(qt, qt)
            acc = s["correct"] / s["total"] if s["total"] > 0 else 0
            lines.append(f"  {label}: {s['correct']}/{s['total']} ({acc:.1%})")

    if stats["weak_topics"]:
        lines.append("\n薄弱主题 (正确率 < 60%):")
        for wt in stats["weak_topics"]:
            lines.append(f"  - {wt['topic']}: {wt['accuracy']:.1%} ({wt['total']}题)")

    return "\n".join(lines)


def get_weak_topics() -> list[str]:
    """获取薄弱主题列表，用于优先出题。

    Returns:
        薄弱主题名称列表
    """
    stats = get_stats()
    return [wt["topic"] for wt in stats["weak_topics"]]


def get_wrong_records(limit: int = 50) -> list[dict]:
    """获取错题记录列表。

    Args:
        limit: 最多返回的记录数

    Returns:
        错题记录列表，每条包含 question、user_answer、topic、quiz_type、timestamp
    """
    history = load_history()
    wrong = [r for r in history if not r.get("is_correct")]
    return wrong[-limit:]


def format_wrong_records(records: list[dict]) -> str:
    """将错题记录格式化为可读字符串。

    Args:
        records: get_wrong_records() 返回的记录列表

    Returns:
        格式化的错题本字符串
    """
    if not records:
        return "暂无错题记录。"

    lines = ["=== 错题本 ==="]
    type_labels = {"fill": "填空题", "choice": "选择题", "judge": "判断题", "unknown": "未知"}
    for i, r in enumerate(records, 1):
        qt = type_labels.get(r.get("quiz_type", "unknown"), r.get("quiz_type", "未知"))
        topic = r.get("topic", "未知")
        lines.append(f"\n--- 第 {i} 题 ({qt} | 主题: {topic}) ---")
        lines.append(f"题目: {r.get('question', '未知')}")
        lines.append(f"你的回答: {r.get('user_answer', '未知')}")
        lines.append(f"时间: {r.get('timestamp', '未知')}")
    return "\n".join(lines)


REVIEW_INTERVALS = [1, 2, 4, 7, 14]


def _calculate_next_review(is_correct: bool, review_count: int) -> str:
    """计算下次复习时间。

    Args:
        is_correct: 本次回答是否正确
        review_count: 已复习次数

    Returns:
        下次复习时间的 ISO 格式字符串
    """
    if not is_correct:
        interval_days = 1
    else:
        idx = min(review_count, len(REVIEW_INTERVALS) - 1)
        interval_days = REVIEW_INTERVALS[idx]
    next_time = datetime.now() + timedelta(days=interval_days)
    return next_time.isoformat()


def update_review_schedule(question: str, is_correct: bool) -> None:
    """更新题目的复习计划。

    Args:
        question: 题目文本
        is_correct: 本次回答是否正确
    """
    _ensure_history_file()
    history = load_history()

    for record in reversed(history):
        if record.get("question") == question:
            review_count = record.get("review_count", 0) + 1
            record["review_count"] = review_count
            record["next_review"] = _calculate_next_review(is_correct, review_count)
            break

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def get_due_reviews(limit: int = 20) -> list[dict]:
    """获取到期需要复习的题目。

    Args:
        limit: 最多返回的记录数

    Returns:
        到期复习记录列表
    """
    history = load_history()
    now = datetime.now().isoformat()
    due = []
    seen_questions = set()

    for r in reversed(history):
        question = r.get("question", "")
        if not question or question in seen_questions:
            continue
        next_review = r.get("next_review")
        if next_review and next_review <= now:
            due.append(r)
            seen_questions.add(question)
        if len(due) >= limit:
            break

    return due


def format_due_reviews(records: list[dict]) -> str:
    """将到期复习记录格式化为可读字符串。

    Args:
        records: get_due_reviews() 返回的记录列表

    Returns:
        格式化的复习计划字符串
    """
    if not records:
        return "暂无到期需复习的题目。"

    lines = ["=== 待复习题目 ==="]
    type_labels = {"fill": "填空题", "choice": "选择题", "judge": "判断题", "unknown": "未知"}
    for i, r in enumerate(records, 1):
        qt = type_labels.get(r.get("quiz_type", "unknown"), r.get("quiz_type", "未知"))
        topic = r.get("topic", "未知")
        review_count = r.get("review_count", 0)
        lines.append(f"\n--- 第 {i} 题 ({qt} | 主题: {topic} | 复习 {review_count} 次) ---")
        lines.append(f"题目: {r.get('question', '未知')}")
        lines.append(f"你的回答: {r.get('user_answer', '未知')}")
    return "\n".join(lines)


def export_to_csv(output_path: str | Path) -> str:
    """导出测验记录为 CSV 文件。

    Args:
        output_path: 输出文件路径

    Returns:
        导出结果消息
    """
    import csv

    history = load_history()
    if not history:
        return "暂无测验记录可导出"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["题目", "用户回答", "是否正确", "题型", "主题", "时间"])
            for r in history:
                writer.writerow([
                    r.get("question", ""),
                    r.get("user_answer", ""),
                    "正确" if r.get("is_correct") else "错误",
                    r.get("quiz_type", ""),
                    r.get("topic", ""),
                    r.get("timestamp", ""),
                ])
        log.info("导出 %d 条记录到 %s", len(history), output_path)
        return f"已导出 {len(history)} 条记录到 {output_path}"
    except Exception as e:
        return f"导出失败: {e}"


def export_wrong_to_csv(output_path: str | Path) -> str:
    """导出错题记录为 CSV 文件。

    Args:
        output_path: 输出文件路径

    Returns:
        导出结果消息
    """
    import csv

    records = get_wrong_records()
    if not records:
        return "暂无错题记录可导出"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["题目", "用户回答", "题型", "主题", "时间"])
            for r in records:
                writer.writerow([
                    r.get("question", ""),
                    r.get("user_answer", ""),
                    r.get("quiz_type", ""),
                    r.get("topic", ""),
                    r.get("timestamp", ""),
                ])
        log.info("导出 %d 条错题到 %s", len(records), output_path)
        return f"已导出 {len(records)} 条错题到 {output_path}"
    except Exception as e:
        return f"导出失败: {e}"
