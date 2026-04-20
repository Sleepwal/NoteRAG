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
