import os
from unittest.mock import patch

from formatter import format_srt, format_text, save_result


class TestFormatSrt:
    def test_single_segment(self):
        segments = [{"text": "你好", "start": 1.25, "end": 3.5}]
        result = format_srt(segments)
        assert result == "1\n00:00:01,250 --> 00:00:03,500\n你好\n"

    def test_multiple_segments(self):
        segments = [
            {"text": "第一段", "start": 0.0, "end": 5.0},
            {"text": "第二段", "start": 5.5, "end": 10.0},
        ]
        result = format_srt(segments)
        expected = (
            "1\n00:00:00,000 --> 00:00:05,000\n第一段\n"
            "\n"
            "2\n00:00:05,500 --> 00:00:10,000\n第二段\n"
        )
        assert result == expected

    def test_empty_segments(self):
        assert format_srt([]) == ""

    def test_hour_overflow(self):
        segments = [{"text": "長音檔", "start": 3661.5, "end": 3665.0}]
        result = format_srt(segments)
        assert "01:01:01,500 --> 01:01:05,000" in result


class TestFormatText:
    def test_single_segment(self):
        segments = [{"text": "你好", "start": 0.0, "end": 1.0}]
        assert format_text(segments) == "你好"

    def test_multiple_segments(self):
        segments = [
            {"text": "第一段", "start": 0.0, "end": 5.0},
            {"text": "第二段", "start": 5.0, "end": 10.0},
        ]
        assert format_text(segments) == "第一段\n第二段"

    def test_empty_segments(self):
        assert format_text([]) == ""


class TestSaveResult:
    @patch("formatter.datetime")
    def test_generates_correct_filename(self, mock_datetime):
        mock_datetime.now.return_value.strftime.return_value = "20260322_143000"

        path = save_result("content", "meeting", "srt")

        assert os.path.basename(path) == "meeting_20260322_143000.srt"
        with open(path, encoding="utf-8") as f:
            assert f.read() == "content"

    @patch("formatter.datetime")
    def test_writes_utf8_content(self, mock_datetime):
        mock_datetime.now.return_value.strftime.return_value = "20260322_143000"

        path = save_result("你好世界", "audio", "txt")

        with open(path, encoding="utf-8") as f:
            assert f.read() == "你好世界"
