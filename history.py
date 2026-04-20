import json
from datetime import datetime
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
    if len(history) > MAX_HISTORY_RECORDS:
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
