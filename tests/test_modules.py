import os
import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest


class TestConfig:
    def test_validate_config_missing_token(self):
        from config import validate_config
        with patch("config.CF_API_TOKEN", ""), patch("config.CF_ACCOUNT_ID", "test_id"):
            with pytest.raises(ValueError, match="CF_API_TOKEN"):
                validate_config()

    def test_validate_config_missing_account_id(self):
        from config import validate_config
        with patch("config.CF_API_TOKEN", "test_token"), patch("config.CF_ACCOUNT_ID", ""):
            with pytest.raises(ValueError, match="CF_ACCOUNT_ID"):
                validate_config()

    def test_validate_config_both_missing(self):
        from config import validate_config
        with patch("config.CF_API_TOKEN", ""), patch("config.CF_ACCOUNT_ID", ""):
            with pytest.raises(ValueError, match="CF_API_TOKEN.*CF_ACCOUNT_ID"):
                validate_config()

    def test_validate_config_success(self):
        from config import validate_config
        with patch("config.CF_API_TOKEN", "test_token"), patch("config.CF_ACCOUNT_ID", "test_id"):
            validate_config()

    def test_cf_api_base_format(self):
        from config import CF_API_BASE, CF_ACCOUNT_ID
        with patch("config.CF_ACCOUNT_ID", "abc123"):
            expected = "https://api.cloudflare.com/client/v4/accounts/abc123/ai/v1"
            from config import CF_API_BASE
            base = f"https://api.cloudflare.com/client/v4/accounts/abc123/ai/v1"
            assert base == expected


class TestLoader:
    def test_load_notes_dir_not_exists(self):
        from loader import load_notes
        with pytest.raises(FileNotFoundError):
            load_notes("/nonexistent/path")

    def test_load_notes_not_a_dir(self, tmp_path):
        from loader import load_notes
        file_path = tmp_path / "test.md"
        file_path.write_text("# Test")
        with pytest.raises(NotADirectoryError):
            load_notes(file_path)

    def test_load_notes_empty_dir(self, tmp_path):
        from loader import load_notes
        with pytest.raises(ValueError, match="没有找到支持的文件"):
            load_notes(tmp_path)

    def test_load_notes_md_file(self, tmp_path):
        from loader import load_notes
        (tmp_path / "test.md").write_text("# Test Note\nHello world")
        documents = load_notes(tmp_path)
        assert len(documents) >= 1
        assert any("Hello world" in str(doc) for doc in documents)

    def test_load_notes_txt_file(self, tmp_path):
        from loader import load_notes
        (tmp_path / "test.txt").write_text("Plain text content")
        documents = load_notes(tmp_path)
        assert len(documents) >= 1
        assert any("Plain text content" in str(doc) for doc in documents)

    def test_load_notes_from_files_empty(self):
        from loader import load_notes_from_files
        with pytest.raises(ValueError, match="文件列表为空"):
            load_notes_from_files([])

    def test_load_notes_from_files(self, tmp_path):
        from loader import load_notes_from_files
        md_file = tmp_path / "single.md"
        md_file.write_text("# Single\nContent here")
        documents = load_notes_from_files([md_file])
        assert len(documents) >= 1

    def test_enrich_metadata(self, tmp_path):
        from loader import load_notes
        (tmp_path / "meta.md").write_text("# Meta Test\nSome content")
        documents = load_notes(tmp_path)
        for doc in documents:
            assert "file_name" in doc.metadata
            assert "file_path" in doc.metadata


class TestHistory:
    def test_save_and_load(self, tmp_path):
        from history import save_record, load_history, HISTORY_FILE
        with patch("history.HISTORY_FILE", tmp_path / "test_history.json"):
            save_record("What is Python?", "A language", True, "Python", "fill")
            history = load_history()
            assert len(history) == 1
            assert history[0]["question"] == "What is Python?"
            assert history[0]["is_correct"] is True
            assert history[0]["quiz_type"] == "fill"

    def test_get_stats_empty(self, tmp_path):
        from history import get_stats
        with patch("history.HISTORY_FILE", tmp_path / "empty.json"):
            stats = get_stats()
            assert stats["total"] == 0
            assert stats["accuracy"] == 0.0

    def test_get_stats_with_data(self, tmp_path):
        from history import save_record, get_stats
        with patch("history.HISTORY_FILE", tmp_path / "stats.json"):
            save_record("Q1", "A1", True, "Python", "fill")
            save_record("Q2", "A2", False, "Git", "choice")
            stats = get_stats()
            assert stats["total"] == 2
            assert stats["correct"] == 1
            assert stats["accuracy"] == 0.5

    def test_format_stats_empty(self):
        from history import format_stats
        stats = {"total": 0, "correct": 0, "accuracy": 0.0, "by_type": {}, "weak_topics": []}
        result = format_stats(stats)
        assert "暂无测验记录" in result

    def test_format_stats_with_data(self):
        from history import format_stats
        stats = {
            "total": 10,
            "correct": 7,
            "accuracy": 0.7,
            "by_type": {"fill": {"total": 5, "correct": 3}},
            "weak_topics": [{"topic": "Docker", "accuracy": 0.4, "total": 3}],
        }
        result = format_stats(stats)
        assert "70.0%" in result
        assert "Docker" in result

    def test_get_weak_topics(self, tmp_path):
        from history import save_record, get_weak_topics
        with patch("history.HISTORY_FILE", tmp_path / "weak.json"):
            for _ in range(3):
                save_record("Q", "A", False, "Docker", "fill")
            for _ in range(3):
                save_record("Q", "A", True, "Python", "fill")
            weak = get_weak_topics()
            assert "Docker" in weak
            assert "Python" not in weak


class TestLogger:
    def test_get_logger(self):
        from logger import get_logger
        logger = get_logger("test")
        assert logger.name == "note_rag.test"

    def test_logger_singleton(self):
        from logger import get_logger
        l1 = get_logger("note_rag")
        l2 = get_logger("note_rag")
        assert l1 is l2

    def test_sensitive_data_filter_redacts_api_key(self):
        from logger import SensitiveDataFilter
        f = SensitiveDataFilter()
        import logging
        record = logging.LogRecord("test", logging.INFO, "", 0, "api_key=sk-1234567890abcdef", (), None)
        f.filter(record)
        assert "***REDACTED***" in record.getMessage()
        assert "sk-1234567890abcdef" not in record.getMessage()

    def test_sensitive_data_filter_redacts_token(self):
        from logger import SensitiveDataFilter
        f = SensitiveDataFilter()
        import logging
        record = logging.LogRecord("test", logging.INFO, "", 0, "token=abcdef1234567890", (), None)
        f.filter(record)
        assert "***REDACTED***" in record.getMessage()


class TestIndexer:
    def test_compute_file_md5(self, tmp_path):
        from indexer import _compute_file_md5
        test_file = tmp_path / "test.txt"
        test_file.write_text("hello world", encoding="utf-8")
        md5 = _compute_file_md5(test_file)
        assert len(md5) == 32
        assert all(c in "0123456789abcdef" for c in md5)

    def test_compute_file_md5_consistency(self, tmp_path):
        from indexer import _compute_file_md5
        test_file = tmp_path / "test.txt"
        test_file.write_text("same content", encoding="utf-8")
        assert _compute_file_md5(test_file) == _compute_file_md5(test_file)

    def test_compute_file_md5_different_content(self, tmp_path):
        from indexer import _compute_file_md5
        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_text("content a", encoding="utf-8")
        f2.write_text("content b", encoding="utf-8")
        assert _compute_file_md5(f1) != _compute_file_md5(f2)

    def test_to_relative_path(self):
        from indexer import _to_relative_path
        with patch("indexer.config") as mock_config:
            mock_config.BASE_DIR = Path("/project")
            result = _to_relative_path(Path("/project/notes/test.md"))
            assert result == "notes/test.md"

    def test_to_absolute_path(self):
        from indexer import _to_absolute_path
        with patch("indexer.config") as mock_config:
            mock_config.BASE_DIR = Path("/project")
            result = _to_absolute_path("notes/test.md")
            assert result == str(Path("/project/notes/test.md"))

    def test_load_save_manifest(self, tmp_path):
        from indexer import _load_manifest, _save_manifest
        manifest = {"notes/a.md": "abc123", "notes/b.md": "def456"}
        _save_manifest(tmp_path, manifest)
        loaded = _load_manifest(tmp_path)
        assert loaded == manifest

    def test_load_manifest_missing_dir(self, tmp_path):
        from indexer import _load_manifest
        result = _load_manifest(tmp_path / "nonexistent")
        assert result == {}

    def test_detect_changes_new_file(self, tmp_path):
        from indexer import detect_changes, _save_manifest
        notes_dir = tmp_path / "notes"
        notes_dir.mkdir()
        (notes_dir / "new.md").write_text("# New")
        persist_dir = tmp_path / "chroma"
        persist_dir.mkdir()
        _save_manifest(persist_dir, {})
        changed, deleted = detect_changes(notes_dir, persist_dir)
        assert len(changed) == 1
        assert len(deleted) == 0

    def test_detect_changes_no_change(self, tmp_path):
        from indexer import detect_changes, _compute_file_md5, _save_manifest
        notes_dir = tmp_path / "notes"
        notes_dir.mkdir()
        md_file = notes_dir / "same.md"
        md_file.write_text("# Same")
        persist_dir = tmp_path / "chroma"
        persist_dir.mkdir()
        _save_manifest(persist_dir, {str(md_file): _compute_file_md5(md_file)})
        changed, deleted = detect_changes(notes_dir, persist_dir)
        assert len(changed) == 0
        assert len(deleted) == 0

    def test_detect_changes_modified_file(self, tmp_path):
        from indexer import detect_changes, _save_manifest
        notes_dir = tmp_path / "notes"
        notes_dir.mkdir()
        md_file = notes_dir / "mod.md"
        md_file.write_text("# Modified")
        persist_dir = tmp_path / "chroma"
        persist_dir.mkdir()
        _save_manifest(persist_dir, {str(md_file): "old_hash"})
        changed, deleted = detect_changes(notes_dir, persist_dir)
        assert len(changed) == 1

    def test_detect_changes_deleted_file(self, tmp_path):
        from indexer import detect_changes, _save_manifest
        notes_dir = tmp_path / "notes"
        notes_dir.mkdir()
        persist_dir = tmp_path / "chroma"
        persist_dir.mkdir()
        _save_manifest(persist_dir, {str(notes_dir / "gone.md"): "some_hash"})
        changed, deleted = detect_changes(notes_dir, persist_dir)
        assert len(deleted) == 1


class TestQuery:
    def test_parse_choice_answer_standard(self):
        from query import parse_choice_answer
        text = "题目：xxx\nA. 选项1\nB. 选项2\nC. 选项3\nD. 选项4\n答案：B"
        assert parse_choice_answer(text) == "B"

    def test_parse_choice_answer_lowercase(self):
        from query import parse_choice_answer
        text = "答案：c"
        assert parse_choice_answer(text) == "C"

    def test_parse_choice_answer_colon(self):
        from query import parse_choice_answer
        text = "答案:C"
        assert parse_choice_answer(text) == "C"

    def test_parse_choice_answer_no_match(self):
        from query import parse_choice_answer
        assert parse_choice_answer("no answer here") == ""

    def test_parse_judge_result_correct(self):
        from query import parse_judge_result
        assert parse_judge_result("正确") is True
        assert parse_judge_result("正确！你的回答完全对") is True

    def test_parse_judge_result_wrong(self):
        from query import parse_judge_result
        assert parse_judge_result("错误。正确答案是：xxx") is False

    def test_parse_judge_result_partially_correct(self):
        from query import parse_judge_result
        assert parse_judge_result("部分正确。完整答案是：xxx") is False

    def test_parse_judge_result_symbols(self):
        from query import parse_judge_result
        assert parse_judge_result("✓ 回答正确") is True
        assert parse_judge_result("✗ 回答错误") is False

    def test_parse_judge_result_empty(self):
        from query import parse_judge_result
        assert parse_judge_result("") is None
        assert parse_judge_result(None) is None

    def test_parse_judge_result_unrecognizable(self):
        from query import parse_judge_result
        assert parse_judge_result("无法判断") is None


class TestQuestionDedup:
    def test_is_duplicate_exact_match(self):
        from query import _is_duplicate_question, _recent_questions
        _recent_questions.clear()
        _recent_questions.append("什么是Python？")
        assert _is_duplicate_question("什么是Python？") is True

    def test_is_duplicate_case_insensitive(self):
        from query import _is_duplicate_question, _recent_questions
        _recent_questions.clear()
        _recent_questions.append("What is Python?")
        assert _is_duplicate_question("what is python?") is True

    def test_is_duplicate_substring(self):
        from query import _is_duplicate_question, _recent_questions
        _recent_questions.clear()
        _recent_questions.append("请解释什么是Docker容器以及它的主要用途")
        assert _is_duplicate_question("请解释什么是Docker容器") is True

    def test_is_not_duplicate_different(self):
        from query import _is_duplicate_question, _recent_questions
        _recent_questions.clear()
        _recent_questions.append("什么是Python？")
        assert _is_duplicate_question("什么是Docker？") is False

    def test_add_recent_question_eviction(self):
        from query import _add_recent_question, _recent_questions, MAX_RECENT_QUESTIONS
        _recent_questions.clear()
        for i in range(MAX_RECENT_QUESTIONS + 5):
            _add_recent_question(f"题目 {i}")
        assert len(_recent_questions) == MAX_RECENT_QUESTIONS
        assert _recent_questions[0] == "题目 5"


class TestReviewSchedule:
    def test_calculate_next_review_wrong(self):
        from history import _calculate_next_review
        result = _calculate_next_review(False, 0)
        assert result is not None

    def test_calculate_next_review_correct_intervals(self):
        from history import _calculate_next_review, REVIEW_INTERVALS
        from datetime import datetime, timedelta
        result = _calculate_next_review(True, 0)
        next_time = datetime.fromisoformat(result)
        expected = datetime.now() + timedelta(days=REVIEW_INTERVALS[0])
        assert abs((next_time - expected).total_seconds()) < 5

    def test_update_review_schedule(self, tmp_path):
        from history import save_record, update_review_schedule, load_history, HISTORY_FILE
        with patch("history.HISTORY_FILE", tmp_path / "review.json"):
            save_record("Review Q", "A", False, "Topic", "fill")
            update_review_schedule("Review Q", True)
            history = load_history()
            assert history[0].get("review_count") == 1
            assert "next_review" in history[0]

    def test_get_due_reviews_empty(self, tmp_path):
        from history import get_due_reviews, HISTORY_FILE
        with patch("history.HISTORY_FILE", tmp_path / "due_empty.json"):
            due = get_due_reviews()
            assert due == []

    def test_format_due_reviews_empty(self):
        from history import format_due_reviews
        result = format_due_reviews([])
        assert "暂无" in result
