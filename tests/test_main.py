from unittest.mock import patch, MagicMock

import pytest


class TestGetDeviceInfo:
    @patch("main.detect_device", return_value=("cuda", False))
    def test_cuda_without_quantize(self, _mock):
        from main import get_device_info

        info = get_device_info()
        assert "CUDA (GPU)" in info
        assert "量化" not in info

    @patch("main.detect_device", return_value=("cuda", True))
    def test_cuda_with_quantize(self, _mock):
        from main import get_device_info

        info = get_device_info()
        assert "CUDA (GPU)" in info
        assert "動態量化" in info

    @patch("main.detect_device", return_value=("mps", False))
    def test_mps(self, _mock):
        from main import get_device_info

        info = get_device_info()
        assert "MPS (Apple GPU)" in info

    @patch("main.detect_device", return_value=("cpu", True))
    def test_cpu(self, _mock):
        from main import get_device_info

        info = get_device_info()
        assert "CPU" in info
        assert "動態量化" in info


class TestValidateAudio:
    def test_none_raises_error(self):
        from main import validate_audio
        import gradio as gr

        with pytest.raises(gr.Error, match="請先上傳音檔"):
            validate_audio(None)

    def test_unsupported_format_raises_error(self):
        from main import validate_audio
        import gradio as gr

        with pytest.raises(gr.Error, match="不支援的音檔格式"):
            validate_audio("file.ogg")

    @pytest.mark.parametrize("ext", [".wav", ".mp3", ".flac", ".m4a"])
    def test_supported_formats_pass(self, ext):
        from main import validate_audio

        validate_audio(f"audio{ext}")


class TestDoTranscribeOom:
    @patch("main.detect_device", return_value=("cuda", False))
    @patch("main.transcriber")
    def test_oom_shows_status_and_retries(self, mock_transcriber, _mock_detect):
        import torch
        from main import do_transcribe, status_text, transcribe_btn, output_text, download_file

        mock_transcriber.ensure_model.return_value = None
        mock_transcriber.transcribe.side_effect = [
            torch.cuda.OutOfMemoryError(),
            [{"text": "ok", "start": 0.0, "end": 1.0}],
        ]
        mock_transcriber.fallback_cpu.return_value = None

        yields = list(do_transcribe("audio.wav", "SRT 字幕"))

        # Should contain OOM status message
        oom_messages = [y for y in yields if status_text in y and "GPU 記憶體不足" in str(y.get(status_text, ""))]
        assert len(oom_messages) == 1

        mock_transcriber.fallback_cpu.assert_called_once()

        # Should eventually complete
        final = yields[-1]
        assert final[status_text] == "轉錄完成"


class TestDoTranscribeErrorMessages:
    @patch("main.detect_device", return_value=("cpu", True))
    @patch("main.transcriber")
    def test_connection_error_suggests_network(self, mock_transcriber, _mock_detect):
        from main import do_transcribe, status_text

        mock_transcriber.ensure_model.side_effect = ConnectionError("connection failed")

        yields = list(do_transcribe("audio.wav", "SRT 字幕"))

        error_yield = [y for y in yields if status_text in y and "網路" in str(y.get(status_text, ""))]
        assert len(error_yield) == 1

    @patch("main.detect_device", return_value=("cpu", True))
    @patch("main.transcriber")
    def test_oserror_with_no_space_suggests_disk(self, mock_transcriber, _mock_detect):
        import errno
        from main import do_transcribe, status_text

        err = OSError(errno.ENOSPC, "No space left on device")
        mock_transcriber.ensure_model.side_effect = err

        yields = list(do_transcribe("audio.wav", "SRT 字幕"))

        error_yield = [y for y in yields if status_text in y and "磁碟" in str(y.get(status_text, ""))]
        assert len(error_yield) == 1

    @patch("main.detect_device", return_value=("cpu", True))
    @patch("main.transcriber")
    def test_generic_error_shows_message(self, mock_transcriber, _mock_detect):
        from main import do_transcribe, status_text

        mock_transcriber.ensure_model.side_effect = RuntimeError("something broke")

        yields = list(do_transcribe("audio.wav", "SRT 字幕"))

        error_yield = [y for y in yields if status_text in y and "模型載入失敗" in str(y.get(status_text, ""))]
        assert len(error_yield) == 1
